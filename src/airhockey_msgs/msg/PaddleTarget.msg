# prediction (intercept_planner) -> ur7e   topic: /prediction/paddle_target
# Where the paddle should be, in the TABLE frame. The ur7e package converts
# this to the robot base frame and to joint motion.
# Published on new observations. Camera silence can also trigger a centered HOME in offense.

uint8 MODE_HOLD = 0           # stay where you are
uint8 MODE_HOME = 1           # move to a ready or wind-up position and stop
uint8 MODE_BLOCK = 2          # move to (x, y) and stop there        [phase 1: side-to-side]
uint8 MODE_STRIKE = 3         # pass through (x, y) with velocity (vx, vy) at `deadline`   [reach goal]

uint8 MODE_DRIVE = 4          # parked puck: strike immediately; deadline = latest allowed contact

std_msgs/Header header        # table frame; capture stamp, or local decision time for watchdog HOLD/HOME
uint8 mode

# Target paddle-center position on the table (m). In phase 1, x is always the
# defense line and only y changes.
float64 x
float64 y

# Desired paddle velocity when it reaches (x, y). Zero for HOLD/HOME/BLOCK.
float64 vx
float64 vy

builtin_interfaces/Time deadline   # predicted puck arrival for BLOCK/STRIKE; latest contact for DRIVE

bool committed                # true once the prediction is stable enough to commit.
                              # false = "pre-position" hint: move gently toward it.
float32 confidence            # 0..1
