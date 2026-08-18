#!/bin/bash
# Set up audio for voice assistant - unmute and set volumes
# Speaker
amixer -c 1 sset 'Headphone' 50 unmute >/dev/null 2>&1
amixer -c 1 sset 'Headphone ZC' on >/dev/null 2>&1
amixer -c 1 sset 'Speaker' 63 unmute >/dev/null 2>&1
amixer -c 1 sset 'PCM' 255 >/dev/null 2>&1
# Mic
amixer -c 1 sset 'PGA' 28 >/dev/null 2>&1
amixer -c 1 sset 'PGA Boost' 1 >/dev/null 2>&1
amixer -c 1 sset 'Aux Boost' 3 >/dev/null 2>&1
amixer -c 1 sset 'Right Input Mixer MicP' on >/dev/null 2>&1
amixer -c 1 sset 'Left Input Mixer MicP' on >/dev/null 2>&1
amixer -c 1 sset 'Main Mic' on >/dev/null 2>&1
# Apply a moderate digital gain to the board microphone. Measurements before
# this change were RMS 0.0116 / peak 0.059 with no clipping, so 120% leaves
# ample headroom while improving wake and command recognition at a distance.
BOARD_MIC="alsa_input.platform-nau8822-sound.stereo-fallback"
pactl set-source-mute "$BOARD_MIC" 0 >/dev/null 2>&1 || true
pactl set-source-volume "$BOARD_MIC" "${VOICE_BOARD_MIC_VOLUME:-120%}" >/dev/null 2>&1 || true
amixer -c 1 sset 'Left Output Mixer LDAC' on >/dev/null 2>&1
amixer -c 1 sset 'Right Output Mixer LDAC' on >/dev/null 2>&1
amixer -c 1 sset 'Right Output Mixer RDAC' on >/dev/null 2>&1
amixer -c 1 sset 'Left Output Mixer RDAC' on >/dev/null 2>&1
echo "Audio setup done (PGA=28, Boost=1, Pulse mic=120%)"
