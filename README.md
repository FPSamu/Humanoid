# Unitree G1 Person Following 🤖
 
Real-time computer vision system that lets a **Unitree G1 humanoid robot** detect, track and follow a person using only a camera.
 
Built as a team project for ITESO's Professional Practicum (PAP) with Prof. Luis Rizo.
 
▶️ **[Watch the demo](https://www.linkedin.com/feed/update/urn:li:activity:7524226138718601216/)**
 
---
 
## How it works
 
1. **Capture.** Frames come from a webcam, an Intel RealSense D435i, the robot's own `videohub` camera service (DDS) or a remote camera served over HTTP.
2. **Detect.** YOLOv8-pose finds the person and their body keypoints in each frame.
3. **Estimate distance.** The shoulder width in normalized image coordinates works as a distance proxy. The robot keeps the person at about 2 meters, with a dead zone to avoid jitter.
4. **Estimate direction.** The midpoint between the shoulders tells the robot whether to turn left or right, with a 10% dead zone around the center.
5. **Move.** Velocity commands are smoothed with acceleration limits and sent to the robot through the Unitree SDK `LocoClient`.
## Safety first
 
- **Dry-run by default.** The script only prints commands unless you pass `--backend robot`.
- **Watchdog.** If the person is not visible for 0.4 s, the robot stops.
- **Fail-safe commands.** Each `Move()` command is only valid for 1 s, so if the process hangs the robot stops by itself.
- **Slower reverse.** The robot walks backwards slower because it cannot see behind it.
- **Acceleration limits** on both forward speed and rotation.
## Tech stack
 
| Area | Tools |
|---|---|
| Robot | Unitree G1, `unitree_sdk2py` (DDS) |
| Onboard computer | NVIDIA Jetson Orin NX (JetPack 5.1.1, Python 3.8) |
| Camera | Intel RealSense D435i, external webcam over HTTP |
| Vision | Ultralytics YOLOv8-pose, OpenCV, PyTorch |
| Language | Python, Bash |
 
## Repository structure
 
```
googleModel/
├── script.py               # Main loop. Capture, detect, decide and move
├── camera_server.py        # Serves a laptop webcam over HTTP for testing
├── setup_jetson.sh         # Offline setup for the robot's onboard computer
├── requirements.txt        # Dependencies for development on a laptop
├── requirements-jetson.txt # Dependencies for the Jetson
└── yolov8s-pose.pt         # Pose model weights (bundled, the robot has no internet)
edt-seguimiento-g1.puml     # Architecture diagram (PlantUML)
```
 
## Quick start
 
**On a laptop (dry run with your webcam)**
 
```bash
cd googleModel
pip install -r requirements.txt
python script.py
```
 
**On the robot**
 
```bash
cd googleModel
./setup_jetson.sh
python script.py --backend robot --iface eth0 --camera-backend videohub --no-display --save-frames recordings/debug
```
 
**With an external camera served from a laptop**
 
```bash
# On the laptop
python camera_server.py
 
# On the robot
python script.py --backend robot --iface eth0 --camera-backend http --camera-url http://<laptop-ip>:8765/frame.jpg
```
 
## Engineering challenges we solved
 
- **No internet on the robot.** The onboard Jetson runs a minimized Ubuntu image with no internet access, so we built an offline install flow that downloads aarch64 wheels on another machine and transfers them over `scp`.
- **PyTorch segfault on Jetson.** The generic aarch64 PyTorch wheel crashed inside YOLO's convolution layers. We traced it to the MKLDNN backend and disabled it.
- **Camera locked by a factory service.** The D435i device is permanently held by the robot's `videohub` service, so we read frames through its DDS RPC interface instead of opening the device directly.
- **Commands accepted but the robot did not move.** We found that the locomotion FSM must be raised step by step (Damp, Lock Stand, Locomotion) before `Move()` has any physical effect.
- **Inverted rotation.** Real hardware tests showed the yaw sign convention was reversed, so we corrected it in the control logic.
- **Camera points at the floor.** The built-in camera is tilted down with no neck movement, so we added an HTTP camera source to test a level external camera before mounting one on the robot's chest.
## Roadmap
 
- [ ] Chest-mounted camera
- [ ] Use the D435i depth channel for distance instead of shoulder width
- [ ] Smoother control loop (PID)
- [ ] Imitate the person's movements
## Team
 
- Samuel Pia Figueroa ([LinkedIn](https://www.linkedin.com/in/samupif) · [GitHub](https://github.com/FPSamu))
- ADD_TEAMMATES_HERE
Supervised by Prof. Luis Rizo, ITESO.
 
