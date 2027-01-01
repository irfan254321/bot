#Requires AutoHotkey v2.0
#SingleInstance Off
Persistent
SetWorkingDir A_ScriptDir
CoordMode "Mouse", "Screen"
SendMode "Event"
SetKeyDelay 15, 25
SetMouseDelay 8
SetControlDelay -1
SetWinDelay -1

; =============================================================================
; RYL Full-AI Bot - Persistent AutoHotkey v2 Input Bridge (800x600 Guest VM)
; =============================================================================
; Protocol (1 line per command via stdin, 1 line reply via stdout):
;   PING
;   MOVE|<x>|<y>
;   NPC_CLICK|<x>|<y>|<hover_ms>|<hold_ms>|<hold_shift>
;   CLICK|<x>|<y>|<button>|<hold_ms>
;   DOUBLE_CLICK|<x>|<y>|<hold_ms>
;   MMB_YAW|<sx>|<sy>|<dx>|<steps>
;   MMB_PITCH|<sx>|<sy>|<dy>|<steps>
;   MOUSE_LOOK|<dx>|<dy>|<steps>
;   KEY_TAP|<key>|<hold_ms>
;   KEY_DOWN|<key>
;   KEY_UP|<key>
;   UNSTICK_STRAFE_JUMP|<strafe_key>|<hold_ms>
;   CHAT_CMD|<text>
;   AUTO_E|ON|OFF
;   DRILL|ON|<gap_ms> | DRILL|OFF
;   HEARTBEAT
;   RELEASE_ALL
;   QUIT
; =============================================================================

InstallKeybdHook()
try DllCall("winmm\timeBeginPeriod", "UInt", 1)

global gHeldKeys := Map()
global gHeldButtons := Map()
global gAutoLootE := false
global gDrillActive := false
global gDrillGapMs := 50
global gLastHeartbeatTick := 0
global gInCommand := false
global gStdIn := FileOpen("*", "r", "UTF-8")
global gStdOut := FileOpen("*", "w", "UTF-8")
global gIsPipe := (DllCall("GetFileType", "Ptr", gStdIn.Handle, "UInt") = 3)

OnExit(CleanupAllInputs)
SetTimer(AutoLootETick, 65)
SetTimer(DrillTick, 25)
WriteReply("READY|AHK_V2")

while true {
    if (gIsPipe) {
        bytesAvail := 0
        ok := DllCall("PeekNamedPipe", "Ptr", gStdIn.Handle, "Ptr", 0, "UInt", 0, "Ptr", 0, "UInt*", &bytesAvail, "Ptr", 0)
        if (!ok) {
            break
        }
        if (bytesAvail = 0) {
            Sleep 10
            continue
        }
    }
    rawLine := ""
    try {
        rawLine := gStdIn.ReadLine()
    } catch {
        break
    }
    if (rawLine = "") {
        if gStdIn.AtEOF {
            break
        }
        Sleep 10
        continue
    }
    line := Trim(rawLine, "`r`n `t")
    if (line = "") {
        continue
    }
    if (line = "QUIT") {
        CleanupAllInputs()
        WriteReply("OK|QUIT")
        break
    }
    uFast := StrUpper(line)
    if (uFast = "HEARTBEAT") {
        gLastHeartbeatTick := A_TickCount
        WriteReply("OK|HEARTBEAT")
        continue
    }
    if (uFast = "PING") {
        WriteReply("PONG")
        continue
    }
    try {
        gInCommand := true
        resp := HandleCommand(line)
        gInCommand := false
        WriteReply(resp)
    } catch as err {
        gInCommand := false
        WriteReply("ERR|" . StrReplace(err.Message, "`n", " "))
    }
}
ExitApp 0

WriteReply(msg) {
    global gStdOut
    gStdOut.WriteLine(msg)
    try DllCall("FlushFileBuffers", "Ptr", gStdOut.Handle)
}

MapKeyName(k) {
    lk := StrLower(Trim(k))
    switch lk {
        case "esc", "escape": return "Escape"
        case "enter", "return": return "Enter"
        case "space": return "Space"
        case "tab": return "Tab"
        case "shift": return "LShift"
        case "ctrl": return "LCtrl"
        case "alt": return "LAlt"
        case "slash", "/": return "/"
        default: return lk
    }
}

MapButtonName(btn) {
    lb := StrLower(Trim(btn))
    switch lb {
        case "right", "r": return "Right"
        case "middle", "m", "mmb": return "Middle"
        default: return "Left"
    }
}

ReleaseHeldKeys() {
    global gHeldKeys
    Critical "On"
    if (gHeldKeys.Count = 0) {
        Critical "Off"
        return
    }
    keys := []
    for key, _ in gHeldKeys {
        keys.Push(key)
    }
    gHeldKeys.Clear()
    Critical "Off"
    for _, key in keys {
        try SendEvent("{" . key . " up}")
    }
}

IsGameWindowActive() {
    return WinActive("ahk_exe Minia.exe")
        || WinActive("Risk Your Life")
        || WinActive("Vikings")
        || WinActive("ahk_exe Client.exe")
        || WinActive("ahk_exe RYL.exe")
}

AutoLootETick() {
    global gAutoLootE, gInCommand
    if (!gAutoLootE || gInCommand) {
        return
    }
    if (!IsGameWindowActive()) {
        return
    }
    try {
        SendEvent("{e down}")
        Sleep 16
        SendEvent("{e up}")
    }
}

DrillTick() {
    global gDrillActive, gDrillGapMs, gLastHeartbeatTick, gInCommand
    if (!gDrillActive || gInCommand) {
        return
    }
    ; Dead-man switch: halt drill immediately if Python heartbeat stops > 3.0s
    if ((A_TickCount - gLastHeartbeatTick) > 3000) {
        gDrillActive := false
        ReleaseHeldKeys()
        return
    }
    if (!IsGameWindowActive()) {
        return
    }
    ; Thread-local zero key/mouse delay so hardware macro cadence (Space -> 50ms -> LClick) stays 1ms crisp
    SetKeyDelay -1, -1
    SetMouseDelay -1
    try {
        SendEvent("{Space down}")
        Sleep 20
        SendEvent("{Space up}")
        if (!gDrillActive || !IsGameWindowActive()) {
            return
        }
        Sleep Max(20, gDrillGapMs)
        if (!gDrillActive || !IsGameWindowActive()) {
            return
        }
        DllCall("mouse_event", "UInt", 0x0002, "Int", 0, "Int", 0, "UInt", 0, "UPtr", 0)
        Sleep 20
        DllCall("mouse_event", "UInt", 0x0004, "Int", 0, "Int", 0, "UInt", 0, "UPtr", 0)
    }
}

DoRelativeDrag(sx, sy, dx, dy, steps) {
    global gHeldButtons
    DllCall("SetCursorPos", "Int", sx, "Int", sy)
    Sleep 15
    Click("Middle Down")
    gHeldButtons["Middle"] := true
    Sleep 22
    prevX := 0
    prevY := 0
    Loop steps {
        curX := Round((dx * A_Index) / steps)
        curY := Round((dy * A_Index) / steps)
        stepX := curX - prevX
        stepY := curY - prevY
        prevX := curX
        prevY := curY
        if (stepX != 0 || stepY != 0) {
            DllCall("mouse_event", "UInt", 0x0001, "Int", stepX, "Int", stepY, "UInt", 0, "UPtr", 0)
        }
        Sleep (dx = 0 ? 8 : 12)
    }
    Sleep 18
    Click("Middle Up")
    if gHeldButtons.Has("Middle") {
        gHeldButtons.Delete("Middle")
    }
}

HandleCommand(line) {
    global gHeldKeys, gHeldButtons
    parts := StrSplit(line, "|")
    cmd := StrUpper(parts[1])

    if (cmd = "PING") {
        return "PONG"
    }

    if (cmd = "RELEASE_ALL") {
        CleanupAllInputs()
        return "OK|RELEASE_ALL"
    }

    if (cmd = "AUTO_E" && parts.Length >= 2) {
        global gAutoLootE
        gAutoLootE := (StrUpper(Trim(parts[2])) = "ON")
        return "OK|AUTO_E|" . (gAutoLootE ? "ON" : "OFF")
    }

    if (cmd = "HEARTBEAT") {
        global gLastHeartbeatTick
        gLastHeartbeatTick := A_TickCount
        return "OK|HEARTBEAT"
    }

    if (cmd = "DRILL" && parts.Length >= 2) {
        global gDrillActive, gDrillGapMs, gLastHeartbeatTick, gAutoLootE
        gDrillActive := (StrUpper(Trim(parts[2])) = "ON")
        if (gDrillActive) {
            gAutoLootE := false
            gLastHeartbeatTick := A_TickCount
            if (parts.Length >= 3) {
                gDrillGapMs := Max(20, Min(300, Integer(parts[3])))
            }
        }
        return "OK|DRILL|" . (gDrillActive ? "ON" : "OFF")
    }

    if (cmd = "MOVE" && parts.Length >= 3) {
        x := Integer(parts[2])
        y := Integer(parts[3])
        DllCall("SetCursorPos", "Int", x, "Int", y)
        return "OK|MOVE"
    }

    ; Hover-Settle Click for 3D DirectX NPCs:
    ; Optional stateless LShift down (shows cursor in Keyboard Mode) -> hover (+3/-3px) -> left click -> LShift up
    if (cmd = "NPC_CLICK" && parts.Length >= 5) {
        global gAutoLootE, gDrillActive
        gAutoLootE := false
        gDrillActive := false
        x := Integer(parts[2])
        y := Integer(parts[3])
        hoverMs := Max(60, Integer(parts[4]))
        holdMs := Max(25, Integer(parts[5]))
        holdShift := (parts.Length >= 6 && Integer(parts[6]) = 1)

        ReleaseHeldKeys()
        Sleep 35
        if (holdShift) {
            SendEvent("{LShift down}")
            gHeldKeys["LShift"] := true
            Sleep 35
        }
        MouseMove(x, y, 0)
        Sleep 25
        DllCall("mouse_event", "UInt", 0x0001, "Int", 3, "Int", 0, "UInt", 0, "UPtr", 0)
        Sleep 25
        DllCall("mouse_event", "UInt", 0x0001, "Int", -3, "Int", 0, "UInt", 0, "UPtr", 0)
        Sleep hoverMs

        Click("Left Down")
        gHeldButtons["Left"] := true
        Sleep holdMs
        Click("Left Up")
        if gHeldButtons.Has("Left") {
            gHeldButtons.Delete("Left")
        }
        if (holdShift) {
            Sleep 25
            SendEvent("{LShift up}")
            if gHeldKeys.Has("LShift") {
                gHeldKeys.Delete("LShift")
            }
        }
        return "OK|NPC_CLICK"
    }

    if (cmd = "CLICK" && parts.Length >= 5) {
        x := Integer(parts[2])
        y := Integer(parts[3])
        btn := MapButtonName(parts[4])
        holdMs := Max(15, Integer(parts[5]))
        wobble := (parts.Length >= 6 && Integer(parts[6]) = 1)

        MouseMove(x, y, 0)
        if (wobble) {
            Sleep 18
            DllCall("mouse_event", "UInt", 0x0001, "Int", 3, "Int", 0, "UInt", 0, "UPtr", 0)
            Sleep 18
            DllCall("mouse_event", "UInt", 0x0001, "Int", -3, "Int", 0, "UInt", 0, "UPtr", 0)
            Sleep 22
        } else {
            Sleep 45
        }
        Click(btn . " Down")
        gHeldButtons[btn] := true
        Sleep holdMs
        Click(btn . " Up")
        if gHeldButtons.Has(btn) {
            gHeldButtons.Delete(btn)
        }
        return "OK|CLICK"
    }

    if (cmd = "DOUBLE_CLICK" && parts.Length >= 4) {
        global gAutoLootE, gDrillActive
        gAutoLootE := false
        gDrillActive := false
        x := Integer(parts[2])
        y := Integer(parts[3])
        holdMs := Max(15, Integer(parts[4]))

        ReleaseHeldKeys()
        MouseMove(x, y, 0)
        Sleep 45
        Loop 2 {
            Click("Left Down")
            gHeldButtons["Left"] := true
            Sleep holdMs
            Click("Left Up")
            if gHeldButtons.Has("Left") {
                gHeldButtons.Delete("Left")
            }
            if (A_Index = 1) {
                Sleep 95
            }
        }
        return "OK|DOUBLE_CLICK"
    }

    ; Strict horizontal camera yaw (dy is locked to 0 so camera never tilts into sky/ground)
    if (cmd = "MMB_YAW" && parts.Length >= 5) {
        sx := Integer(parts[2])
        sy := Integer(parts[3])
        dx := Integer(parts[4])
        steps := Max(2, Integer(parts[5]))
        DoRelativeDrag(sx, sy, dx, 0, steps)
        return "OK|MMB_YAW"
    }

    ; Strict vertical camera pitch correction (dx is locked to 0)
    if (cmd = "MMB_PITCH" && parts.Length >= 5) {
        sx := Integer(parts[2])
        sy := Integer(parts[3])
        dy := Integer(parts[4])
        steps := Max(2, Integer(parts[5]))
        DoRelativeDrag(sx, sy, 0, dy, steps)
        return "OK|MMB_PITCH"
    }

    ; Pure relative mouselook for Keyboard Mode steering/pitch (no Middle Click, no SetCursorPos)
    if (cmd = "MOUSE_LOOK" && parts.Length >= 4) {
        dx := Integer(parts[2])
        dy := Integer(parts[3])
        steps := Max(1, Integer(parts[4]))
        prevX := 0
        prevY := 0
        Loop steps {
            u := A_Index / steps
            t := u * u * (3.0 - 2.0 * u)
            curX := Round(dx * t)
            curY := Round(dy * t)
            stepX := curX - prevX
            stepY := curY - prevY
            prevX := curX
            prevY := curY
            if (stepX != 0 || stepY != 0) {
                DllCall("mouse_event", "UInt", 0x0001, "Int", stepX, "Int", stepY, "UInt", 0, "UPtr", 0)
            }
            Sleep (A_Index = 1 || A_Index = steps ? 5 : 3)
        }
        return "OK|MOUSE_LOOK"
    }

    if (cmd = "KEY_TAP" && parts.Length >= 3) {
        key := MapKeyName(parts[2])
        holdMs := Max(15, Integer(parts[3]))
        SendEvent("{" . key . " down}")
        Sleep holdMs
        SendEvent("{" . key . " up}")
        return "OK|KEY_TAP"
    }

    ; Atomic timed key sequence: KEY_SEQ|x:250,6:50,7:50,8:50,3:50,z:40|35
    if (cmd = "KEY_SEQ" && parts.Length >= 2) {
        SetKeyDelay -1, -1
        seqRaw := Trim(parts[2])
        holdMs := (parts.Length >= 3) ? Max(15, Min(250, Integer(parts[3]))) : 25
        items := StrSplit(seqRaw, ",")
        for _, item in items {
            if (!IsGameWindowActive()) {
                return "ERR|KEY_SEQ_FOCUS_LOST"
            }
            pair := StrSplit(Trim(item), ":")
            if (pair.Length < 1 || Trim(pair[1]) = "") {
                continue
            }
            kName := MapKeyName(pair[1])
            waitMs := (pair.Length >= 2) ? Max(10, Min(5000, Integer(pair[2]))) : 50
            SendEvent("{" . kName . " down}")
            Sleep holdMs
            SendEvent("{" . kName . " up}")
            if (waitMs > 0) {
                Sleep waitMs
            }
        }
        return "OK|KEY_SEQ"
    }

    if (cmd = "KEY_DOWN" && parts.Length >= 2) {
        key := MapKeyName(parts[2])
        SendEvent("{" . key . " down}")
        gHeldKeys[key] := true
        return "OK|KEY_DOWN"
    }

    if (cmd = "KEY_UP" && parts.Length >= 2) {
        key := MapKeyName(parts[2])
        SendEvent("{" . key . " up}")
        if gHeldKeys.Has(key) {
            gHeldKeys.Delete(key)
        }
        return "OK|KEY_UP"
    }

    ; Multi-mode obstacle unstick:
    ;   "w" -> pure W + Space double forward jump (clears low town fences, curbs, stairs)
    ;   "a"/"d" -> W + A/D + Space wide diagonal strafe-jump around trees/pillars
    ;   "s" -> back up S (620ms) out of house/corner pocket, then resume W + Space forward jump
    if (cmd = "UNSTICK_STRAFE_JUMP" && parts.Length >= 3) {
        rawMode := StrLower(Trim(parts[2]))
        holdMs := Max(200, Integer(parts[3]))
        if (rawMode = "s") {
            if gHeldKeys.Has("w") {
                SendEvent("{w up}")
                gHeldKeys.Delete("w")
            }
            SendEvent("{s down}")
            gHeldKeys["s"] := true
            Sleep holdMs
            SendEvent("{s up}")
            if gHeldKeys.Has("s") {
                gHeldKeys.Delete("s")
            }
            Sleep 45
            SendEvent("{w down}")
            gHeldKeys["w"] := true
            Sleep 60
            SendEvent("{Space down}")
            Sleep 50
            SendEvent("{Space up}")
            return "OK|UNSTICK_STRAFE_JUMP"
        }
        if (rawMode = "w") {
            SendEvent("{w down}")
            gHeldKeys["w"] := true
            Sleep 45
            SendEvent("{Space down}")
            Sleep 50
            SendEvent("{Space up}")
            Sleep Max(260, holdMs // 2)
            SendEvent("{Space down}")
            Sleep 50
            SendEvent("{Space up}")
            Sleep 60
            SendEvent("{w down}")
            return "OK|UNSTICK_STRAFE_JUMP"
        }
        strafeKey := MapKeyName(rawMode)
        SendEvent("{w down}")
        gHeldKeys["w"] := true
        SendEvent("{" . strafeKey . " down}")
        gHeldKeys[strafeKey] := true
        Sleep 65
        SendEvent("{Space down}")
        Sleep 50
        SendEvent("{Space up}")
        Sleep holdMs
        SendEvent("{Space down}")
        Sleep 50
        SendEvent("{Space up}")
        Sleep 65
        SendEvent("{" . strafeKey . " up}")
        if gHeldKeys.Has(strafeKey) {
            gHeldKeys.Delete(strafeKey)
        }
        SendEvent("{w down}")
        return "OK|UNSTICK_STRAFE_JUMP"
    }

    if (cmd = "CHAT_CMD" && parts.Length >= 2) {
        global gAutoLootE, gDrillActive
        gAutoLootE := false
        gDrillActive := false
        text := parts[2]
        ReleaseHeldKeys()
        Sleep 250
        Send "{Enter}"
        Sleep 85
        SendText(text)
        Sleep 60
        Send "{Enter}"
        Sleep 80
        return "OK|CHAT_CMD"
    }

    return "ERR|UNKNOWN_CMD:" . cmd
}

IsBotContextActive() {
    return WinActive("ahk_exe Minia.exe")
        || WinActive("Risk Your Life")
        || WinActive("Vikings")
        || WinActive("ahk_exe Client.exe")
        || WinActive("ahk_exe RYL.exe")
        || WinActive("ahk_exe powershell.exe")
        || WinActive("ahk_exe pwsh.exe")
        || WinActive("ahk_exe WindowsTerminal.exe")
        || WinActive("ahk_exe cmd.exe")
}

#HotIf IsBotContextActive()
$F10:: {
    CleanupAllInputs()
    try SoundBeep(440, 140)
    ExitApp 99
}

~F9:: {
    CleanupAllInputs()
}
#HotIf

CleanupAllInputs(reason := "", code := 0) {
    global gHeldKeys, gHeldButtons, gAutoLootE, gDrillActive
    Critical "On"
    gAutoLootE := false
    gDrillActive := false
    btns := []
    for btn, _ in gHeldButtons {
        btns.Push(btn)
    }
    gHeldButtons.Clear()
    Critical "Off"
    ReleaseHeldKeys()
    for _, btn in btns {
        try Click(btn . " Up")
    }
}
