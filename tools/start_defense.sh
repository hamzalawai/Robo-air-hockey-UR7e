#!/usr/bin/env bash
# Run from the sourced workspace after placement, with the arm stationary.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
arm_cfg=install/ur7e/share/ur7e/config/ur7e.yaml
table_cfg=install/airhockey_bringup/share/airhockey_bringup/config/table.yaml
for file in "$arm_cfg" "$table_cfg" table_to_base_live.yaml; do
    [[ -r "$file" ]] || { echo "Missing $file" >&2; exit 1; }
done
restore=false
strike=false
mode_args=()
height_args=()
for arg in "$@"; do
    case "$arg" in
        --restore-speed) restore=true ;;
        --offense) strike=true; mode_args=(--offense) ;;
        --current-height) height_args=(-p play.use_current_height:=true) ;;
        *) echo 'Usage: bash tools/start_defense.sh [--restore-speed] [--current-height] [--offense]' >&2; exit 2 ;;
    esac
done
if [[ $restore == true ]]; then
    # A stop during preflight must exit the shell before it can launch the controller.
    trap 'exit 130' INT
    trap 'exit 143' TERM
fi
python3 tools/check_defense_inputs.py "${mode_args[@]}"

restore_speed() {
    echo 'Restoring pickup speed to 20%.'
    timeout 8s ros2 service call /io_and_status_controller/set_speed_slider \
        ur_msgs/srv/SetSpeedSliderFraction '{speed_slider_fraction: 0.20}' &&
    timeout 6s ros2 topic echo --no-daemon --once --filter 'abs(m.data - 20.0) < 1.0' \
        /speed_scaling_state_broadcaster/speed_scaling std_msgs/msg/Float64 ||
        echo '20% feedback unconfirmed. Check the pendant before pickup or homing.' >&2
}
if [[ $restore == true ]]; then
    trap restore_speed EXIT
fi
speed_fraction=$(python3 - "$arm_cfg" <<'PY'
import sys
import yaml
with open(sys.argv[1]) as config:
    speed = float(yaml.safe_load(config)['/**']['ros__parameters']['play']['expected_driver_scaling'])
if not 0 < speed <= 1:
    sys.exit('Invalid supervised play speed in the installed ur7e.yaml')
print(speed)
PY
)
echo "Requesting gameplay slider fraction $speed_fraction. Restore 20% after stopping play."
response=$(timeout 8s ros2 service call /io_and_status_controller/set_speed_slider \
    ur_msgs/srv/SetSpeedSliderFraction "{speed_slider_fraction: $speed_fraction}")
if [[ "$response" != *'success=True'* ]]; then
    echo "Driver did not confirm the slider request: $response" >&2
    exit 1
fi
if ! timeout 6s ros2 topic echo --no-daemon --once --filter "abs(m.data - 100 * $speed_fraction) < 1.0" \
        /speed_scaling_state_broadcaster/speed_scaling std_msgs/msg/Float64; then
    echo "Effective speed fraction $speed_fraction was not confirmed. Check the pendant and driver." >&2
    exit 1
fi
if [[ $restore == true ]]; then
    # Stay in this shell so the EXIT trap also restores the slider on Ctrl+C.
    runner=(ros2)
else
    runner=(exec ros2)
fi
"${runner[@]}" run ur7e arm_controller_node --ros-args --params-file "$arm_cfg" \
    --params-file "$table_cfg" -p table_registration:="$PWD/table_to_base_live.yaml" -p trace_timing:=true \
    -p play.strike_enabled:="$strike" "${height_args[@]}"
