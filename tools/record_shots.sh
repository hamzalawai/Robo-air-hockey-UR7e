#!/usr/bin/env bash
# Record a rosbag of shots for offline development of tracking/prediction.
# Usage: bash tools/record_shots.sh <bag_name> [--images] [--offense]
set -euo pipefail
usage() { echo "Usage: $0 <bag_name> [--images] [--offense]" >&2; exit 2; }
[[ $# -ge 1 ]] || usage
bag=$1
shift
images=false
offense=false
for arg in "$@"; do
    case "$arg" in
        --images) images=true ;;
        --offense) offense=true ;;
        *) usage ;;
    esac
done

# rosbag2 can finish a recording after skipping every unknown project message.
if ! ros2 pkg prefix airhockey_msgs >/dev/null 2>&1; then
    workspace=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
    if [[ -r "$workspace/install/setup.bash" ]]; then
        set +u  # colcon's generated setup reads optional environment variables
        source "$workspace/install/setup.bash"
        set -u
    fi
    if ! ros2 pkg prefix airhockey_msgs >/dev/null 2>&1; then
        echo 'Recording requires airhockey_msgs. Build the workspace and source install/setup.bash in the ROS 2 terminal.' >&2
        exit 1
    fi
fi

topics=(
    /vision/table_calibration /vision/puck_detection /vision/puck_state
    /prediction/goal_crossing /prediction/box_crossing /prediction/paddle_target /ur7e/arm_status /ur7e/play_travel_times
    /airhockey_preview/prediction/goal_crossing /airhockey_preview/prediction/box_crossing
    /airhockey_preview/prediction/paddle_target
    /rosout /io_and_status_controller/robot_program_running /io_and_status_controller/safety_mode
    /scaled_joint_trajectory_controller/controller_state
    /scaled_joint_trajectory_controller/follow_joint_trajectory/_action/status
    /airhockey/timing /joint_states /speed_scaling_state_broadcaster/speed_scaling /tf /tf_static
)
if [[ $offense == true ]]; then
    topics+=(/prediction/strike_window /ur7e/rejected_strike /ur7e/completed_strike /vision/crease_center_table
             /airhockey_preview/prediction/strike_window /airhockey_preview/ur7e/rejected_strike)
fi
if [[ $images == true ]]; then
    topics+=(/vision/overhead/image_raw)
fi
exec ros2 bag record --include-hidden-topics -o "$bag" "${topics[@]}"
