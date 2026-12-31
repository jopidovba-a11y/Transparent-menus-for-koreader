local Blitbuffer = require("ffi/blitbuffer")
local DataStorage = require("datastorage")
local Device = require("device")
local LuaSettings = require("luasettings")
local SpinWidget = require("ui/widget/spinwidget")
local UIManager = require("ui/uimanager")
local WidgetContainer = require("ui/widget/container/widgetcontainer")
local T = require("ffi/util").template
local _ = require("gettext")
local logger = require("logger")

local Screen = Device.screen

local DEFAULT_TRANSPARENCY = 28
local LIGHT_GRAY = 0xEE
-- Any alpha below 1 makes UIManager repaint what is underneath before the menu.
local INVALIDATION_ALPHA = 0.99

local settings = LuaSettings:open(DataStorage:getSettingsDir() .. "/transparentmenus.lua")

local function clampTransparency(value)
    if type(value) ~= "number" or value ~= value then
        return DEFAULT_TRANSPARENCY
    end
    return math.max(0, math.min(100, math.floor(value + 0.5)))
end

-- Module level: FileManager and ReaderUI instances must share the same values.
local config = {
    enabled = settings:nilOrTrue("enabled"),
    transparency = clampTransparency(settings:readSetting("transparency")),
    scope = settings:readSetting("scope") == "book" and "book" or "all",
    clear_text = settings:nilOrTrue("clear_text"),
}

-- Set to false to disable background blur on black and white screens.
local BLUR_ON_GRAYSCALE = true
local BLUR_MAX = 20
local blur_available = BLUR_ON_GRAYSCALE or Device:hasColorScreen()
config.blur = blur_available
    and math.max(0, math.min(BLUR_MAX, math.floor(tonumber(settings:readSetting("blur") or 0) or 0)))
    or 0

local stopped = false
local hooks_installed = false
local paperbg_hooked = false
local paperbg_warned = false
local overlay_depth, light_depth, dialog_depth = 0, 0, 0
local window_patches = setmetatable({}, { __mode = "k" })
local alpha_patches = setmetatable({}, { __mode = "k" })
-- Track only ToggleSwitch option cells, so their default white borders can be
-- omitted on transparent menus without affecting other FrameContainers.
local toggle_cell_frames = setmetatable({}, { __mode = "k" })

local function isConfigured()
    return not stopped and config.enabled and config.transparency > 0
end

local function isActive()
    if not isConfigured() then return false end
    if config.scope == "all" then return true end
    local ReaderUI = package.loaded["apps/reader/readerui"]
    local reader = ReaderUI and ReaderUI.instance
    return reader ~= nil and reader.document ~= nil
end

local function isLightColor(color)
    return color and color:getColor8().a >= LIGHT_GRAY
end

-- Calls paint(dx, dy, dw, dh) for the pieces that make up a rounded rectangle.
local function forRoundedRect(w, h, radius, paint)
    radius = math.max(0, math.min(math.floor(radius or 0), math.floor(w / 2), math.floor(h / 2)))
    if radius == 0 then
        paint(0, 0, w, h)
        return
    end
    paint(0, radius, w, h - 2 * radius)
    for row = 0, radius - 1 do
        local dy = radius - row - 0.5
        local inset = math.ceil(radius - math.sqrt(radius * radius - dy * dy))
        local row_w = w - 2 * inset
        if row_w > 0 then
            paint(inset, row, row_w, 1)
            paint(inset, h - 1 - row, row_w, 1)
        end
    end
end

local function blendRoundedRect(bb, x, y, w, h, radius, color)
    forRoundedRect(w, h, radius, function(dx, dy, dw, dh)
        bb:blendRectRGB32(x + dx, y + dy, dw, dh, color)
    end)
end

local function copyRegion(bb, x, y, w, h)
    local copy = Blitbuffer.new(w, h, bb:getType())
    copy:setInverse(bb:getInverse())
    copy:blitFrom(bb, 0, 0, x, y, w, h)
    return copy
end

local ffi = require("ffi")

-- One 1-D pass over raw bytes: every byte is a channel in MuPDF's output formats.
-- Long inner loops over one line keep it fast with or without the LuaJIT compiler.
local function blurPass(src, dst, lines, length, line_step, pixel_step, bpp, kernel, radius)
    local padded = ffi.new("double[?]", length + 2 * radius)
    local sum = ffi.new("double[?]", length)
    for l = 0, lines - 1 do
        for c = 0, bpp - 1 do
            local base = l * line_step + c
            for p = 0, length + 2 * radius - 1 do
                local q = p - radius
                if q < 0 then q = 0 elseif q >= length then q = length - 1 end
                padded[p] = src[base + q * pixel_step]
            end
            ffi.fill(sum, length * 8)
            for i = 0, 2 * radius do
                local weight = kernel[i]
                for p = 0, length - 1 do
                    sum[p] = sum[p] + padded[p + i] * weight
                end
            end
            for p = 0, length - 1 do
                dst[base + p * pixel_step] = sum[p] + 0.5
            end
        end
    end
end

-- Separable Gaussian blur, in place.
local function gaussianBlur(bb, sigma)
    local radius = math.max(1, math.ceil(sigma * 2))
    local kernel = ffi.new("double[?]", 2 * radius + 1)
    local total = 0
    for i = -radius, radius do
        local weight = math.exp(-(i * i) / (2 * sigma * sigma))
        kernel[i + radius] = weight
        total = total + weight
    end
    for i = 0, 2 * radius do
        kernel[i] = kernel[i] / total
    end

    local w, h = bb:getWidth(), bb:getHeight()
    local bpp, stride = bb:getBytesPerPixel(), tonumber(bb.stride)
    local data = ffi.cast("uint8_t*", bb.data)
    local temp = ffi.new("uint8_t[?]", stride * h)
    blurPass(data, temp, h, w, stride, bpp, bpp, kernel, radius)
    blurPass(temp, data, w, h, bpp, stride, bpp, kernel, radius)
end

-- Last blur, reused while what is under the menu does not change.
local blur_cache = {}

-- Blurring a 1/4 size copy keeps the per-pixel work low; MuPDF does the scaling.
local function blurBehind(bb, x, y, w, h, radius)
    -- Each level adds 2 screen pixels of blur. Weak levels shrink the copy less,
    -- otherwise the blocks of the upscale show through.
    local factor = config.blur <= 2 and 2 or config.blur <= 8 and 4 or 8
    local sigma = 2 * config.blur / factor
    local region, small, smooth

    local ok, err = pcall(function()
        local mupdf = require("ffi/mupdf")
        region = copyRegion(bb, x, y, w, h)

        small = mupdf.scaleBlitBuffer(region,
            math.max(1, math.floor(w / factor)), math.max(1, math.floor(h / factor)))
        local bytes = tonumber(small.stride) * small:getHeight()
        local source = ffi.string(small.data, bytes)
        local key = config.blur .. ":" .. w .. "x" .. h
        if blur_cache.key == key and blur_cache.source == source then
            ffi.copy(small.data, blur_cache.result, bytes)
        else
            gaussianBlur(small, sigma)
            blur_cache.key, blur_cache.source = key, source
            blur_cache.result = ffi.string(small.data, bytes)
        end
        smooth = mupdf.scaleBlitBuffer(small, w, h)
        smooth:setInverse(bb:getInverse())
        forRoundedRect(w, h, radius, function(dx, dy, dw, dh)
            bb:blitFrom(smooth, x + dx, y + dy, dx, dy, dw, dh)
        end)
    end)

    if region then region:free() end
    if small then small:free() end
    if smooth then smooth:free() end
    if not ok then logger.warn("Transparent Menus: blur failed:", err) end
end

local function paperEffects()
    if not paperbg_hooked then return end
    local effects = require("ui/widget/container/framecontainer")._paperbg_effects
    return type(effects) == "function" and effects or nil
end

local function applyPaperBG(widget, bb, x, y)
    local effects = paperEffects()
    if not effects then return end
    local ok, err = pcall(effects, widget, bb, x, y)
    if not ok and not paperbg_warned then
        paperbg_warned = true
        logger.warn("Transparent Menus: PaperBG menu effects failed:", err)
    end
end

local function blendBacking(frame, bb, x, y)
    local size = frame:getSize()
    local fx, fy = math.ceil(x), math.ceil(y)
    local w = math.ceil(frame.width or size.w)
    local h = math.ceil(frame.height or size.h)

    -- Some menus extend past the screen edges, so clip before blending.
    local left, top = math.max(0, fx), math.max(0, fy)
    local right = math.min(Screen:getWidth(), fx + w)
    local bottom = math.min(Screen:getHeight(), fy + h)
    if right <= left or bottom <= top then return end

    local radius = frame.radius
    if radius and frame.bordersize then
        radius = radius + frame.bordersize
    end
    if left ~= fx or top ~= fy or right ~= fx + w or bottom ~= fy + h then
        radius = 0
    end
    w, h = right - left, bottom - top

    if config.blur > 0 then
        blurBehind(bb, left, top, w, h, radius)
    end

    local alpha = math.floor((100 - config.transparency) * 255 / 100 + 0.5)
    if alpha > 0 and not paperEffects() then
        blendRoundedRect(bb, left, top, w, h, radius,
            Blitbuffer.ColorRGB32(255, 255, 255, alpha))
    elseif alpha > 0 then
        -- The page underneath already has paper and warm light, so they must not be
        -- multiplied again: build the opaque menu background, then mix the page back.
        local page = copyRegion(bb, left, top, w, h)
        bb:paintRoundedRect(left, top, w, h, Blitbuffer.COLOR_WHITE, radius)
        applyPaperBG(frame, bb, x, y)
        bb:addblitFrom(page, left, top, 0, 0, w, h, config.transparency / 100)
        page:free()
    end

    -- A blur seen through the white veil spans very few grays, which band badly
    -- on a 16 level e-ink panel. Dithering restores the gradient.
    if config.blur > 0 and not Device:hasColorScreen() then
        local flat = copyRegion(bb, left, top, w, h)
        bb:ditherblitFrom(flat, left, top, 0, 0, w, h)
        flat:free()
    end
end

local function installPaintHooks()
    local FrameContainer = require("ui/widget/container/framecontainer")
    local LineWidget = require("ui/widget/linewidget")
    local UnderlineContainer = require("ui/widget/container/underlinecontainer")
    local ToggleSwitch = require("ui/widget/toggleswitch")
    local Geom = require("ui/geometry")

    paperbg_hooked = FrameContainer._paperbg_hooked == true

    -- ToggleSwitch builds each choice as a focusable FrameContainer. Remember
    -- those exact frames; their white color is an intentionally invisible
    -- border on opaque menus, but becomes visible when the background is clear.
    local toggleSwitchInit = ToggleSwitch.init
    ToggleSwitch.init = function(switch, ...)
        local result = toggleSwitchInit(switch, ...)
        -- Every bottom-menu choice (view mode, render mode, margins, columns,
        -- etc.) is represented by one of these focusable FrameContainers.
        for _, row in ipairs(switch.toggle_content or {}) do
            for _, cell in ipairs(row) do
                toggle_cell_frames[cell] = true
            end
        end
        return result
    end

    local framePaint = FrameContainer.paintTo
    local linePaint = LineWidget.paintTo
    local underlinePaint = UnderlineContainer.paintTo

    local function paintWithoutBackground(frame, bb, x, y, ...)
        -- Must be false, not nil: ConfigPanel and MenuBar (bottom menu) inherit
        -- a white background from their class, which nil would expose again.
        local own = rawget(frame, "background")

        -- ToggleSwitch's unselected cells use white for both background and
        -- border. The background is removed below, but that white border would
        -- remain visible. Omit only that border while preserving the cell's
        -- original outer size and content position.
        local restore_toggle_border
        if toggle_cell_frames[frame] and frame.bordersize and frame.bordersize > 0
            and isLightColor(frame.color) then
            frame:getSize() -- populate FrameContainer's effective padding values
            local border = frame.bordersize
            restore_toggle_border = {
                bordersize = border,
                padding_top = rawget(frame, "padding_top"),
                padding_bottom = rawget(frame, "padding_bottom"),
                padding_left = rawget(frame, "padding_left"),
                padding_right = rawget(frame, "padding_right"),
                effective_top = frame._padding_top,
                effective_bottom = frame._padding_bottom,
                effective_left = frame._padding_left,
                effective_right = frame._padding_right,
            }
            frame.bordersize = 0
            -- Compensate for the removed border so getSize() and the child
            -- position remain identical to KOReader's normal layout.
            frame.padding_top = restore_toggle_border.effective_top + border
            frame.padding_bottom = restore_toggle_border.effective_bottom + border
            frame.padding_left = restore_toggle_border.effective_left + border
            frame.padding_right = restore_toggle_border.effective_right + border
        end

        rawset(frame, "background", false)
        local ok, err = pcall(framePaint, frame, bb, x, y, ...)
        rawset(frame, "background", own)

        if restore_toggle_border then
            frame.bordersize = restore_toggle_border.bordersize
            frame.padding_top = restore_toggle_border.padding_top
            frame.padding_bottom = restore_toggle_border.padding_bottom
            frame.padding_left = restore_toggle_border.padding_left
            frame.padding_right = restore_toggle_border.padding_right
            frame._padding_top = restore_toggle_border.effective_top
            frame._padding_bottom = restore_toggle_border.effective_bottom
            frame._padding_left = restore_toggle_border.effective_left
            frame._padding_right = restore_toggle_border.effective_right
        end

        if not ok then error(err, 0) end
    end

    FrameContainer.paintTo = function(frame, bb, x, y, ...)
        if overlay_depth == 0 or not isLightColor(frame.background) then
            return framePaint(frame, bb, x, y, ...)
        end
        if dialog_depth > 0 and bb == Screen.bb then
            return paintWithoutBackground(frame, bb, x, y, ...)
        end

        -- Only the outermost light frame gets a backing; nested ones are hidden.
        local outer = light_depth == 0
        if outer then
            if bb ~= Screen.bb then
                return framePaint(frame, bb, x, y, ...)
            end
            blendBacking(frame, bb, x, y)
        end
        light_depth = light_depth + 1
        paintWithoutBackground(frame, bb, x, y, ...)
        light_depth = light_depth - 1
    end

    LineWidget.paintTo = function(line, bb, x, y, ...)
        if overlay_depth > 0 and isLightColor(line.background) then return end
        return linePaint(line, bb, x, y, ...)
    end

    UnderlineContainer.paintTo = function(underline, bb, x, y, ...)
        if overlay_depth == 0 or not isLightColor(underline.color) then
            return underlinePaint(underline, bb, x, y, ...)
        end
        -- Same layout as the original, without the white underline.
        local size = underline:getSize()
        if underline.dimen then
            underline.dimen.x, underline.dimen.y = x, y
        else
            underline.dimen = Geom:new{ x = x, y = y, w = size.w, h = size.h }
        end
        underline._painted = true

        local content_y = y
        if underline.vertical_align == "center" then
            content_y = y + math.floor((size.h - underline[1]:getSize().h) / 2)
        elseif underline.vertical_align == "bottom" then
            content_y = y + size.h - underline[1]:getSize().h
        end
        underline[1]:paintTo(bb, x, content_y)
    end
end

local function installMenuHooks()
    local IconWidget = require("ui/widget/iconwidget")
    local ImageWidget = require("ui/widget/imagewidget")
    local TouchMenu = require("ui/widget/touchmenu")
    local ConfigDialog = require("ui/widget/configdialog")

    local iconInit = IconWidget.init
    IconWidget.init = function(icon, ...)
        if isConfigured() then
            icon.alpha = true
        end
        return iconInit(icon, ...)
    end

    -- ImageWidget dims by lightening its whole rectangle, which shows as a pale
    -- box over a translucent menu. Fade only the icon's own pixels instead.
    local imagePaint = ImageWidget.paintTo
    ImageWidget.paintTo = function(image, bb, x, y, ...)
        if not (image.dim and image.alpha and overlay_depth > 0 and bb == Screen.bb) then
            return imagePaint(image, bb, x, y, ...)
        end
        local size = image:getSize()
        local under = copyRegion(bb, x, y, size.w, size.h)
        image.dim = false
        local ok, err = pcall(imagePaint, image, bb, x, y, ...)
        image.dim = true
        if ok then
            bb:addblitFrom(under, x, y, 0, 0, size.w, size.h, 0.5)
        end
        under:free()
        if not ok then error(err, 0) end
    end


    -- The bottom menu is a full-screen dialog; only dialog_frame is visible.
    local dialogPaint = ConfigDialog.paintTo
    ConfigDialog.paintTo = function(dialog, bb, x, y, ...)
        local frame, container = dialog.dialog_frame, dialog[1]
        -- skip_paint: the dialog is temporarily hidden, so don't leave a veil.
        if dialog.skip_paint or bb ~= Screen.bb
            or not (frame and container and container.dimen) or not isActive() then
            return dialogPaint(dialog, bb, x, y, ...)
        end

        local size = frame:getSize()
        local frame_x = x + math.floor((container.dimen.w - size.w) / 2)
        local frame_y = y + container.dimen.h - size.h
        local light = isLightColor(frame.background)
        if light then
            blendBacking(frame, bb, frame_x, frame_y)
        end

        local old_dialog, old_overlay = dialog_depth, overlay_depth
        dialog_depth, overlay_depth = old_dialog + 1, old_overlay + 1
        local ok, err = pcall(dialogPaint, dialog, bb, x, y, ...)
        dialog_depth, overlay_depth = old_dialog, old_overlay
        if not ok then error(err, 0) end
    end
end

local function attachPaintContext(widget)
    if window_patches[widget] then return end
    local original = widget.paintTo
    if type(original) ~= "function" then return end
    local own = rawget(widget, "paintTo")

    local function wrapper(window, bb, x, y, ...)
        if not isActive() then
            return original(window, bb, x, y, ...)
        end
        local old_overlay, old_light = overlay_depth, light_depth
        overlay_depth, light_depth = old_overlay + 1, 0
        local ok, result = pcall(original, window, bb, x, y, ...)
        overlay_depth, light_depth = old_overlay, old_light
        if not ok then error(result, 0) end
        return result
    end

    window_patches[widget] = { own = own, wrapper = wrapper }
    widget.paintTo = wrapper
end

local function detachPaintContext(widget)
    local patch = window_patches[widget]
    -- If someone wrapped on top of us, keep the entry to avoid wrapping twice.
    if patch and rawget(widget, "paintTo") == patch.wrapper then
        rawset(widget, "paintTo", patch.own)
        window_patches[widget] = nil
    end
end

local function setWindowAlpha(widget)
    local alpha = widget.alpha
    -- Leave booleans (ImageWidget flag) and already translucent windows alone.
    if alpha ~= nil and (type(alpha) ~= "number" or alpha < 1) then return end
    alpha_patches[widget] = alpha or false
    widget.alpha = INVALIDATION_ALPHA
end

local function restoreWindowAlpha(widget)
    local saved = alpha_patches[widget]
    if saved == nil then return end
    widget.alpha = saved or nil
    alpha_patches[widget] = nil
end

local function syncWindow(widget, active)
    if widget.covers_fullscreen then return end
    if active then
        attachPaintContext(widget)
        setWindowAlpha(widget)
    else
        restoreWindowAlpha(widget)
        detachPaintContext(widget)
    end
end

local function installWindowHooks()
    local show, close = UIManager.show, UIManager.close

    UIManager.show = function(manager, widget, ...)
        if widget then
            syncWindow(widget, isActive())
        end
        return show(manager, widget, ...)
    end

    UIManager.close = function(manager, widget, ...)
        local result = close(manager, widget, ...)
        if widget then
            restoreWindowAlpha(widget)
            detachPaintContext(widget)
        end
        return result
    end
end

-- HTML is rendered on an opaque white page. Multiplying it over what was there
-- drops the white and keeps text, images and selection highlights.
local function paintOverBackground(paint, widget, bb, x, y, ...)
    local size = widget:getSize()
    local under = copyRegion(bb, x, y, size.w, size.h)
    paint(widget, bb, x, y, ...)
    local over = copyRegion(bb, x, y, size.w, size.h)

    local a = ffi.cast("uint8_t*", over.data)
    local b = ffi.cast("uint8_t*", under.data)
    local last = tonumber(over.stride) * over:getHeight() - 1
    -- The page corner is white: if it was stored dark, night mode inverts the bytes.
    if a[0] < 128 then
        for i = 0, last do a[i] = 255 - math.floor(((255 - a[i]) * (255 - b[i]) + 127) / 255) end
    else
        for i = 0, last do a[i] = (a[i] * b[i] + 127) / 255 end
    end

    bb:blitFrom(over, x, y, 0, 0, size.w, size.h)
    over:free()
    under:free()
end

local function installTextHook()
    local TextBoxWidget = require("ui/widget/textboxwidget")
    local HtmlBoxWidget = require("ui/widget/htmlboxwidget")
    local textPaint = TextBoxWidget.paintTo
    local htmlPaint = HtmlBoxWidget.paintTo

    -- Boxes that stay opaque inside a menu still need paper and warm light.
    local function paintBoxed(paint, widget, bb, x, y, ...)
        paint(widget, bb, x, y, ...)
        if overlay_depth > 0 and bb == Screen.bb then
            applyPaperBG(widget, bb, x, y)
        end
    end

    -- TextBoxWidget blits its own white buffer: draw only its dark pixels instead.
    TextBoxWidget.paintTo = function(box, bb, x, y, ...)
        local text_bb = box._bb
        if overlay_depth == 0 or not config.clear_text or bb ~= Screen.bb
            or not text_bb or text_bb:getType() ~= Blitbuffer.TYPE_BB8
            or box.line_num_to_image or not isLightColor(box.bgcolor) then
            return paintBoxed(textPaint, box, bb, x, y, ...)
        end
        box.dimen.x, box.dimen.y = x, y
        local h = text_bb:getHeight()
        -- Inverted, the buffer works as an alpha mask (white becomes 0).
        text_bb:invertRect(0, 0, box.width, h)
        bb:colorblitFrom(text_bb, x, y, 0, 0, box.width, h, Blitbuffer.COLOR_BLACK)
        text_bb:invertRect(0, 0, box.width, h)
    end

    HtmlBoxWidget.paintTo = function(box, bb, x, y, ...)
        -- RGB565 is excluded: its bytes are not color channels.
        if overlay_depth == 0 or not config.clear_text or bb ~= Screen.bb
            or bb:getType() == Blitbuffer.TYPE_BBRGB16 then
            return paintBoxed(htmlPaint, box, bb, x, y, ...)
        end
        return paintOverBackground(htmlPaint, box, bb, x, y, ...)
    end
end

local function installHooks()
    if hooks_installed then return end
    installPaintHooks()
    installMenuHooks()
    installTextHook()
    installWindowHooks()
    hooks_installed = true
end

local TransparentMenus = WidgetContainer:extend{
    name = "transparentmenus",
    is_doc_only = false,
}

function TransparentMenus:isTransparencyActive()
    return isActive()
end

function TransparentMenus:syncOpenWindows()
    local active = isActive()
    for _, window in ipairs(UIManager._window_stack or {}) do
        if window.widget then
            syncWindow(window.widget, active)
        end
    end
end

function TransparentMenus:setOption(key, value, touchmenu_instance)
    config[key] = value
    settings:saveSetting(key, value)
    settings:flush()

    self:syncOpenWindows()
    if touchmenu_instance then
        touchmenu_instance:updateItems()
    else
        UIManager:setDirty("all", "ui")
    end
end

function TransparentMenus:showTransparencySpin(touchmenu_instance)
    UIManager:show(SpinWidget:new{
        title_text = _("Menu transparency (%)"),
        value = config.transparency,
        value_min = 0,
        value_max = 100,
        value_step = 5,
        value_hold_step = 10,
        default_value = DEFAULT_TRANSPARENCY,
        ok_text = _("Set"),
        callback = function(spin)
            self:setOption("transparency", clampTransparency(spin.value), touchmenu_instance)
        end,
    })
end

function TransparentMenus:showBlurSpin(touchmenu_instance)
    UIManager:show(SpinWidget:new{
        title_text = _("Background blur (0 = off)"),
        value = config.blur,
        value_min = 0,
        value_max = BLUR_MAX,
        value_step = 1,
        value_hold_step = 5,
        default_value = 0,
        ok_text = _("Set"),
        callback = function(spin)
            self:setOption("blur", spin.value, touchmenu_instance)
        end,
    })
end

function TransparentMenus:init()
    stopped = false
    installHooks()
    self:syncOpenWindows()
    if self.ui and self.ui.menu then
        self.ui.menu:registerToMainMenu(self)
    end
end

function TransparentMenus:addToMainMenu(menu_items)
    local function scopeItem(text, scope)
        return {
            text = text,
            radio = true,
            checked_func = function() return config.scope == scope end,
            callback = function(touchmenu_instance)
                self:setOption("scope", scope, touchmenu_instance)
            end,
        }
    end

    menu_items.transparent_menus = {
        text = _("Transparent menus"),
        sorting_hint = "tools",
        sub_item_table = {
            {
                text = _("Enable transparency"),
                checked_func = function() return config.enabled end,
                callback = function(touchmenu_instance)
                    self:setOption("enabled", not config.enabled, touchmenu_instance)
                end,
                separator = true,
            },
            {
                text = _("Transparent text boxes"),
                checked_func = function() return config.clear_text end,
                callback = function(touchmenu_instance)
                    self:setOption("clear_text", not config.clear_text, touchmenu_instance)
                end,
            },
            {
                text_func = function()
                    local scope_text = config.scope == "all" and _("Everywhere") or _("Only inside books")
                    return T(_("Apply to: %1"), scope_text)
                end,
                sub_item_table = {
                    scopeItem(_("Everywhere (including dashboard)"), "all"),
                    scopeItem(_("Only inside books"), "book"),
                },
            },
            {
                text_func = function()
                    return T(_("Transparency: %1%"), config.transparency)
                end,
                keep_menu_open = true,
                callback = function(touchmenu_instance)
                    self:showTransparencySpin(touchmenu_instance)
                end,
            },
            {
                text_func = function()
                    return T(_("Background blur: %1"), config.blur)
                end,
                enabled_func = function() return blur_available end,
                keep_menu_open = true,
                callback = function(touchmenu_instance)
                    self:showBlurSpin(touchmenu_instance)
                end,
            },
        },
    }
end

function TransparentMenus:stopPlugin()
    stopped = true
    for widget in pairs(alpha_patches) do
        restoreWindowAlpha(widget)
    end
    return true
end

return TransparentMenus
