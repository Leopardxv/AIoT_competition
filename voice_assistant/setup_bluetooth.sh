#!/bin/bash
# Keep the BBH headset connected and make it the only voice I/O route.
set -u

BBH_MAC="5A:4D:F7:B4:5F:25"
BBH_ID="${BBH_MAC//:/_}"
DEVICE_PATH="/org/bluez/hci0/dev_${BBH_ID}"
CARD="bluez_card.${BBH_ID}"
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
export PULSE_SERVER="${PULSE_SERVER:-unix:${XDG_RUNTIME_DIR}/pulse/native}"
export LC_ALL=C
LAST_READY_ROUTE=""
STUCK_FLAG="/run/user/$(id -u)/bbh-audio-stuck"
RECOVERY_STATE="/run/user/$(id -u)/bbh-audio-recovery.state"
SOFT_ESCALATION_SECONDS=180
HARD_COOLDOWN_SECONDS=300
KERNEL_AUDIO_ERROR_PATTERN='urb .* submission failed|sending frame failed'

log() {
    printf '[BBH] %s\n' "$*"
}

is_connected() {
    timeout 3s busctl --system get-property org.bluez "$DEVICE_PATH" \
        org.bluez.Device1 Connected 2>/dev/null | grep -q 'b true'
}

wait_for_pulse() {
    local attempt
    for attempt in {1..10}; do
        pactl info >/dev/null 2>&1 && return 0
        sleep 1
    done
    return 1
}

route_bbh() {
    local profile current_profile sink source input

    pactl list cards short 2>/dev/null | awk -v card="$CARD" '$2 == card {found=1} END {exit !found}' || return 1
    current_profile=$(pactl list cards 2>/dev/null | awk -v card="$CARD" '
        $0 == "Name: " card {found=1}
        found && /^Active Profile:/ {print $3; exit}
    ')

    # A2DP has no microphone. Prefer headset_head_unit so both ASR/KWS input
    # and TTS output are on BBH, even though this profile has voice bandwidth.
    for profile in headset_head_unit handsfree_head_unit; do
        if [ "$current_profile" = "$profile" ] || \
                pactl set-card-profile "$CARD" "$profile" >/dev/null 2>&1; then
            sleep 1
            sink=$(pactl list sinks short 2>/dev/null | awk -v id="$BBH_ID" '$2 ~ /^bluez_(sink|output)\./ && index($2, id) {print $2; exit}')
            source=$(pactl list sources short 2>/dev/null | awk -v id="$BBH_ID" '$2 ~ /^bluez_(source|input)\./ && index($2, id) {print $2; exit}')
            if [ -n "$sink" ] && [ -n "$source" ]; then
                pactl set-default-sink "$sink"
                pactl set-default-source "$source"
                # Mild input gain helps the 8 kHz HFP microphone without the
                # clipping/noise amplification caused by setting it near 150%.
                pactl set-source-mute "$source" 0 >/dev/null 2>&1 || true
                pactl set-source-volume "$source" "${VOICE_BBH_MIC_VOLUME:-120%}" >/dev/null 2>&1 || true
                while read -r input; do
                    [ -n "$input" ] && pactl move-sink-input "$input" "$sink" >/dev/null 2>&1 || true
                done < <(pactl list sink-inputs short 2>/dev/null | awk '{print $1}')
                current_route="profile=$profile sink=$sink source=$source"
                if [ "$current_route" != "$LAST_READY_ROUTE" ]; then
                    log "ready: $current_route"
                    LAST_READY_ROUTE="$current_route"
                fi
                return 0
            fi
        fi
    done

    log "BBH connected, but its microphone profile is not ready"
    return 1
}

connect_bbh() {
    # A stale discovery request and an unfinished A2DP session were causing
    # BlueZ 'resource busy' retries. Stop discovery before a bounded connect.
    timeout 3s busctl --system call org.bluez /org/bluez/hci0 \
        org.bluez.Adapter1 StopDiscovery >/dev/null 2>&1 || true
    timeout 8s busctl --system call org.bluez "$DEVICE_PATH" \
        org.bluez.Device1 Connect >/dev/null 2>&1 || true
}

recover_fake_connection() {
    local now last_soft=0 last_hard=0 mode="soft"
    now=$(date +%s)
    if [ -r "$RECOVERY_STATE" ]; then
        read -r last_soft last_hard < "$RECOVERY_STATE" || true
        last_soft=${last_soft:-0}
        last_hard=${last_hard:-0}
    fi
    rm -f "$STUCK_FLAG"

    # A second fake-audio detection shortly after a normal reconnect means
    # BlueZ's Connected property is stale at controller level. Escalate, but
    # rate-limit btusb resets so a damaged headset cannot create a reset loop.
    if [ $((now - last_soft)) -le "$SOFT_ESCALATION_SECONDS" ] && \
            [ $((now - last_hard)) -ge "$HARD_COOLDOWN_SECONDS" ]; then
        mode="hard"
    fi

    LAST_READY_ROUTE=""
    if [ "$mode" = "hard" ]; then
        log "fake HFP audio repeated; hard-resetting Bluetooth controller"
        if sudo -n /usr/local/sbin/bci-bt-hard-reset; then
            last_hard=$now
            # Re-register PulseAudio's BlueZ endpoints after hci0 returns.
            systemctl --user restart pulseaudio.service >/dev/null 2>&1 || true
            sleep 4
            wait_for_pulse || true
            connect_bbh
            sleep 10
        else
            log "hard reset unavailable; falling back to a soft reconnect"
            mode="soft"
        fi
    fi

    if [ "$mode" = "soft" ]; then
        log "fake HFP audio detected; reconnecting headset"
        timeout 5s bluetoothctl disconnect "$BBH_MAC" >/dev/null 2>&1 || true
        sleep 3
        connect_bbh
        sleep 8
    fi
    last_soft=$now
    printf '%s %s\n' "$last_soft" "$last_hard" > "$RECOVERY_STATE"
}

kernel_sco_failed() {
    # BlueZ's Connected property and PulseAudio's RUNNING state can both stay
    # true after the USB Bluetooth controller has stopped accepting SCO audio.
    # Two controller-send failures within one guard interval are a stronger
    # signal than UI state and warrant the same bounded recovery as stuck PCM.
    local count
    count=$(journalctl -k --since '-10 seconds' --no-pager 2>/dev/null | \
        grep -Ec "$KERNEL_AUDIO_ERROR_PATTERN" || true)
    [ "${count:-0}" -ge 2 ]
}

wait_for_pulse || {
    log "PulseAudio is unavailable"
    exit 1
}

log "managing BBH $BBH_MAC"
while true; do
    if kernel_sco_failed; then
        log "kernel reports a broken SCO transport; marking HFP audio stale"
        printf '%s kernel-sco-failure\n' "$(date +%s)" > "$STUCK_FLAG"
    fi
    if [ -e "$STUCK_FLAG" ]; then
        recover_fake_connection
        continue
    fi
    if is_connected; then
        if ! route_bbh; then
            # PulseAudio can restart after BlueZ has already reported a
            # connection, which means it never receives the add-device event.
            # A bounded reconnect recreates that event without restarting AI.
            log "refreshing Bluetooth audio discovery"
            timeout 5s bluetoothctl disconnect "$BBH_MAC" >/dev/null 2>&1 || true
            sleep 2
            connect_bbh
            sleep 6
            continue
        fi
        sleep 8
        continue
    fi

    LAST_READY_ROUTE=""
    log "connecting"
    connect_bbh
    # BlueZ Connect() is asynchronous. Let it settle before the next try so
    # parallel A2DP/HFP attempts cannot keep the controller in busy state.
    sleep 12
done
