# Tesi_Project — UR5e + ZED 2i + ArUco + CLIK

Ispezione automatica e inseguimento di marker ArUco con un braccio **UR5e** e una camera stereo **ZED 2i** montata sull'end-effector.
Il controllo è un **CLIK del secondo ordine** (Closed-Loop Inverse Kinematics) scritto in C++ con KDL. Tutto è in un unico pacchetto
ROS 2 Humble, `agricultural_robot`, provato in **Gazebo Fortress** e su **URSim** (robot UR simulato con il driver ufficiale).

| | |
|---|---|
| Robot | Universal Robots UR5e (6 giunti) |
| Camera | ZED 2i (stereo, baseline 12 cm), simulata in Gazebo; frame controllato `zed_left_camera_frame_optical` |
| Marker | ArUco `DICT_ARUCO_ORIGINAL`, lato 0,12 m, ID 201–204 |
| Software | ROS 2 Humble, Gazebo Fortress (`ign`), KDL, OpenCV, ros2_control |
| Ambiente | Docker (`tesi_ros2_humble`, base `osrf/ros:humble-desktop`) |

---

## Indice

1. [Cosa fa il sistema](#1-cosa-fa-il-sistema)
2. [Struttura del repository](#2-struttura-del-repository)
3. [Ambiente Docker e build](#3-ambiente-docker-e-build)
4. [Simulazione in Gazebo](#4-simulazione-in-gazebo)
5. [CLIK: modi, topic e parametri](#5-clik-modi-topic-e-parametri)
6. [Ispezione multi-marker](#6-ispezione-multi-marker)
7. [Inseguimento di un marker in movimento](#7-inseguimento-di-un-marker-in-movimento)
8. [URSim e robot reale](#8-ursim-e-robot-reale)
9. [Modo giunti del CLIK (opzionale)](#9-modo-giunti-del-clik-opzionale)
10. [Test e strumenti di diagnosi](#10-test-e-strumenti-di-diagnosi)
11. [Risultati e dati](#11-risultati-e-dati)
12. [Problemi frequenti](#12-problemi-frequenti)
13. [Limiti noti e lavoro futuro](#13-limiti-noti-e-lavoro-futuro)
14. [Crediti e licenze](#14-crediti-e-licenze)

---

## 1. Cosa fa il sistema

```
Gazebo (robot, mondo, camera) ──ros_gz_bridge──► /zed/left|right/image, camera_info, /clock
        │
        ▼
aruco_detector.py  (OpenCV, mono + stereo)  ──►  /aruco/markers  +  TF  zed_left_camera_frame_optical → aruco_<id>
        │
        ├─► inspection_node.py ──► /clik/target_pose  ┐
        └─► marker_tracker.py  ──► /clik/track_pose   ┤
                                                      ▼
                                                  clik_node  (200 Hz)
                                                      │  6 posizioni dei giunti [rad]
                                                      ▼
                    /forward_position_controller/commands  ──►  ros2_control ──► robot (Gazebo / URSim / UR5e)
                                                      ▲
                                  /joint_states ──────┘   (stato iniziale, sicurezza, gate)
```

- **Rilevamento** (`aruco_detector.py`): OpenCV `cv2.aruco` + `solvePnP` (IPPE) in mono; con la seconda camera, triangolazione dei 4 angoli e
  raffinamento Levenberg–Marquardt (`stereo_pose.py`). La normale stereo ha 0,1–0,4° di errore a 0,30 m, contro i 6–8° della sola vista frontale mono.
- **Controllo** (`clik_core.hpp`, `clik_node.cpp`): legge `q̈ = J#(ẍ_d + K_D(ẋ_d − J q̇) + K_P e − J̇ q̇)` con pseudo-inversa smorzata (DLS) a
  smorzamento variabile in base alla manipolabilità `w`, smorzamento nello spazio nullo, saturazioni di velocità e accelerazione dei giunti.
  Riferimento quintico + SLERP (punto-punto) oppure filtro del 2° ordine (inseguimento).
- **Ispezione** (`inspection_node.py`): macchina a stati a 20 Hz che mappa i marker con una scansione, sceglie la configurazione IK (`ur5e_select.py`),
  controlla le collisioni (`ur5e_collision.py`, nuvola di punti ZED in `obstacle_map_node.py`), fotografa ogni marker a 0,30 m perpendicolare e scrive un rapporto.
- **Inseguimento** (`marker_tracker.py` + `tracking_guard.py`): tiene la camera a 0,30 m davanti a un marker che si muove.

---

## 2. Struttura del repository

```
Tesi_Project/
├── agricultural_robot/              pacchetto ROS 2 (ament_cmake)
│   ├── CMakeLists.txt, package.xml
│   ├── config/
│   │   ├── clik.yaml                parametri CLIK per simulazione (Gazebo)
│   │   ├── clik_real.yaml           parametri CLIK per URSim / robot reale (gate, divergenza, limiti)
│   │   ├── inspection.yaml          parametri dell'ispezione
│   │   ├── tracking.yaml            parametri di tracker, guard e marker_mover
│   │   ├── aruco_detector.yaml      parametri del rilevatore (dizionario, stereo, debug)
│   │   ├── obstacle_map.yaml        mappa di ostacoli dalla nuvola di punti
│   │   ├── initial_positions.yaml   posa iniziale dei giunti in simulazione
│   │   ├── ur_controllers.yaml      controller ros2_control
│   │   └── ur5e/                    parametri cinematici, limiti, masse, mesh
│   ├── include/agricultural_robot/clik_core.hpp   algoritmo CLIK (senza ROS, testabile da solo)
│   ├── src/clik_node.cpp            nodo ROS 2 del CLIK
│   ├── launch/
│   │   ├── ur_sim_control.launch.py simulazione completa (Gazebo + controller + bridge + rilevamento)
│   │   ├── clik.launch.py           solo il CLIK (con clik.yaml)
│   │   ├── inspection.launch.py     ispezione
│   │   └── tracking.launch.py       inseguimento (+ marker_mover con move:=true)
│   ├── scripts/
│   │   ├── aruco_detector.py        rilevamento mono/stereo, TF dei marker
│   │   ├── stereo_pose.py           triangolazione e raffinamento della posa
│   │   ├── inspection_node.py       ispezione multi-marker
│   │   ├── ur5e_select.py           IK analitica e scelta della configurazione
│   │   ├── ur5e_collision.py        modello di collisione (capsule, ZED, ostacoli, nuvola)
│   │   ├── obstacle_map_node.py     nuvola di punti → mappa di voxel
│   │   ├── marker_tracker.py        inseguimento del marker
│   │   ├── tracking_guard.py        filtro di sicurezza tra tracker e CLIK
│   │   ├── tracking_start.py        porta la camera davanti al marker prima del tracking
│   │   ├── marker_mover.py          muove il cartello in Gazebo (traiettoria nota)
│   │   ├── move_rel.py              sposta la camera di (dx, dy, dz) in base_link
│   │   ├── prova_arresto.py         misura la distanza di arresto
│   │   ├── track_lag.py, plot_w.py, verifica_copertura.py   analisi
│   │   └── aruco_tf_broadcaster.py  (verifica indipendente con aruco_ros)
│   ├── urdf/                        ur5e_zed2.urdf.xacro (robot + ZED + sensori), macro UR e ZED
│   ├── worlds/                      default.sdf, multi_marker.sdf, inspection_table.sdf, tracking.sdf
│   ├── models/                      aruco_tag, aruco_tag_202, _203, _204
│   ├── meshes/, rviz/
│   └── test/                        test_clik_core.cpp, test_inspection_logic.py, ...
├── inspection_results/              rapporti, foto e CSV delle ispezioni (una cartella per corsa)
├── tracking_results/                CSV e riepiloghi delle prove di inseguimento
├── Dockerfile                       immagine dell'ambiente (se presente nel ramo)
└── README.md
```

---

## 3. Ambiente Docker e build

Il codice sta sull'host (`~/tesi_ws`) ed è montato nel container come `~/ros2_ws/src`. `build/`, `install/` e `log/` vivono nel container.

```bash
# host
start_tesi                      # alias: avvia tesi_container dall'immagine tesi_ros2_humble
connect_tesi                    # apre un'altra shell nello stesso container (abilita anche il display per RViz)
```

Build, nel container:

```bash
cd ~/ros2_ws
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-select agricultural_robot
source install/setup.bash
ros2 pkg executables agricultural_robot        # deve elencare clik_node e gli script
```

Note:
- Usa sempre `--symlink-install`. Se hai compilato prima senza, cancella `build/agricultural_robot` e `install/agricultural_robot`.
- Dopo ogni `apt`/`rosdep` nel container, dall'host: `docker commit tesi_container tesi_ros2_humble` (il container parte con `--rm`: le modifiche si perdono).
- Verifica della GPU: `glxinfo -B | grep "OpenGL renderer"` non deve dire `llvmpipe`.
- Dopo aver aggiunto modelli o mondi, rifai `colcon build`.

---

## 4. Simulazione in Gazebo

Un terminale per comando, ognuno con `source install/setup.bash`.

```bash
# 1. Simulazione (mondo a scelta; per il CLIK serve forward_position_controller)
ros2 launch agricultural_robot ur_sim_control.launch.py \
  initial_joint_controller:=forward_position_controller \
  world_file:=$(ros2 pkg prefix agricultural_robot)/share/agricultural_robot/worlds/multi_marker.sdf

# opzioni: senza finestra Gazebo e senza RViz
#   gazebo_gui:=false launch_rviz:=false

# 2. CLIK (parametri: config/clik.yaml)
ros2 launch agricultural_robot clik.launch.py
```

Mondi disponibili:

| File | Contenuto |
|---|---|
| `default.sdf` | un cartello, ID 201, in (0, 1, 0): prove semplici e tracking |
| `multi_marker.sdf` | 4 cartelli: 201 e 202 raggiungibili, 203 fuori portata, 204 lontano |
| `inspection_table.sdf` | 4 cartelli con robot su tavolo (usare `ground_z` e `gt_markers` coerenti nello yaml) |
| `tracking.sdf` | mondo per le prove di inseguimento |

Controlli rapidi:

```bash
ros2 control list_controllers                              # forward_position_controller e joint_state_broadcaster attivi
ros2 topic hz /forward_position_controller/commands        # ~200 Hz
ros2 topic echo /clik/error --once                         # [ex ey ez eox eoy eoz |e_p| |e_o| w]
ros2 run tf2_ros tf2_echo base_link zed_left_camera_frame_optical
ros2 topic echo /aruco/markers --once                      # marker visto?
ros2 run rqt_image_view rqt_image_view /aruco/debug_image  # contorni, assi, errore di riproiezione
```

Muovere la camera a mano (mantiene l'orientamento):

```bash
python3 ~/ros2_ws/src/agricultural_robot/scripts/move_rel.py 0 0.03 0     # 3 cm in y (base_link)
python3 ~/ros2_ws/src/agricultural_robot/scripts/move_rel.py 0.2 0 0      # 20 cm in x
```

Posa di prova con un obiettivo davanti a un marker (camera a 0,30 m, perpendicolare):

```bash
ros2 topic pub --once /clik/target_pose geometry_msgs/msg/PoseStamped "{
  header: {frame_id: aruco_201},
  pose: {position: {x: 0.0, y: 0.0, z: 0.30},
         orientation: {x: 0.7071, y: 0.7071, z: 0.0, w: 0.0}}}"
```

---

## 5. CLIK: modi, topic e parametri

### Ingressi e uscite di `clik_node`

| Topic | Tipo | Direzione | Uso |
|---|---|---|---|
| `/clik/target_pose` | `PoseStamped` (qualsiasi frame TF) | in | obiettivo **punto-punto** (quintico + SLERP) |
| `/clik/track_pose` | `PoseStamped` | in | obiettivo di **inseguimento** (filtro del 2° ordine), flusso continuo |
| `/clik/joint_target` | `Float64MultiArray` (6 rad) | in | obiettivo nello **spazio dei giunti** (vedi sez. 9) |
| `/joint_states` | `JointState` | in | stato iniziale e controlli di sicurezza |
| `/speed_scaling_state_broadcaster/speed_scaling` | `Float64` | in | slider di PolyScope (solo robot reale/URSim) |
| `/io_and_status_controller/robot_program_running` | `Bool` | in | gate sul programma External Control (solo reale/URSim) |
| `/forward_position_controller/commands` | `Float64MultiArray` | out | 6 posizioni dei giunti [rad], 200 Hz |
| `/clik/error` | `Float64MultiArray` | out | `[ex ey ez eox eoy eoz |e_p| |e_o| w]` |
| `/clik/current_pose`, `/clik/desired_pose` | `PoseStamped` | out | posa del CLIK e riferimento istantaneo |

La modalità la decide l'ultimo topic su cui è arrivato un obiettivo; il passaggio tra i modi parte dal riferimento corrente (nessun salto).

### Parametri principali (`config/clik.yaml`)

| Parametro | Valore | Effetto |
|---|---|---|
| `tip_link` | `zed_left_camera_frame_optical` | il CLIK muove direttamente la camera |
| `control_rate` | 200 Hz | frequenza del ciclo |
| `kp_pos` / `kd_pos` | 100 / 20 | smorzamento critico (K_D = 2√K_P) |
| `kp_ori` / `kd_ori` | 200 / 20 | l'errore in quaternione vale circa θ/2: per ζ = 1 serve K_P,o = K_D²/2 |
| `lambda_max`, `manipulability_threshold` | 0,10 / 0,03 | DLS: smorzamento massimo e soglia di `w` |
| `kd_null` | 10 | smorzamento nelle direzioni singolari |
| `max_pos_error`, `max_ori_error` | 0,05 m / 0,30 rad | saturazione dell'errore nella legge |
| `max_joint_vel`, `max_joint_acc` | 1,0 rad/s / 4,0 rad/s² | limiti dei giunti |
| `max_lin_vel`, `max_ang_vel`, `min_duration` | 0,15 m/s / 0,6 rad/s / 1 s | durata del quintico |
| `track_omega` | 4 rad/s | banda del filtro d'inseguimento (ritardo a regime 2v/ω) |
| `max_reach` | 1,02 m | rifiuta obiettivi oltre questa distanza dalla spalla |

Il CLIK è **cinematico**: integra internamente `q` e `q̇` e invia `q` al controller. I giunti misurati servono solo per l'inizializzazione, per i controlli di
sicurezza (limiti, divergenza) e, in modo `velocity`, per la correzione della deriva.

---

## 6. Ispezione multi-marker

Il nodo mappa i marker intorno alla base, sceglie quelli raggiungibili e li fotografa a 0,30 m, perpendicolari.

```bash
# terminali: 1) simulazione  2) CLIK  3) ispezione
ros2 launch agricultural_robot ur_sim_control.launch.py initial_joint_controller:=forward_position_controller \
  world_file:=$(ros2 pkg prefix agricultural_robot)/share/agricultural_robot/worlds/multi_marker.sdf
ros2 launch agricultural_robot clik.launch.py
ros2 launch agricultural_robot inspection.launch.py

ros2 topic echo /inspection/state        # stato corrente della macchina a stati
```

Fasi: scansione (12 pose a 0,45 m dall'asse e 0,75 m di quota) → classificazione (raggiungibile / fuori portata) → per ogni marker tappe a 0,55 e 0,40 m
(+ viste oblique ±30° solo se le pose stereo sono meno di 5) → foto a 0,30 m con verifica e fino a 2 correzioni → rapporto → ritorno a HOME.

Uscite in `inspection_results/<data_ora>/`: `rapporto.csv`, `diagnosi_normale.csv`, `marker_<id>.png`.

Parametri chiave (`config/inspection.yaml`):

| Parametro | Valore | Effetto |
|---|---|---|
| `scan_radius`, `scan_height` | 0,45 m, 0,75 m | posizione della camera in scansione |
| `approach_distances` | [0,55, 0,40, 0,30] m | tappe; l'ultima è la distanza della foto |
| `verify_pos_tol` | 5 mm | tolleranza di posizione (norma 3D) alla foto |
| `verify_ang_tol_stereo_deg` / `_mono_deg` | 1,2° / 2,0° | tolleranza sull'asse ottico |
| `use_ik_selection`, `sel_w_min` | true, 0,03 | selezione della configurazione IK, soglia di manipolabilità |
| `use_collision`, `collision_margin` | true, 0,02–0,04 m | collisioni sulle pose e sui percorsi |
| `use_pointcloud` | true | ostacoli non noti dalla nuvola ZED |
| `safety_stop_margin`, `track_stop_rad`, `joint_timeout` | 10 mm, 0,05 rad, 2 s | monitor di sicurezza (SAFE_STOP) |
| `gt_markers` | lista | posa vera dei marker (solo simulazione, per l'errore "ground truth") |
| `use_joint_mode` | false | invia i `q` scelti direttamente al CLIK (sez. 9) |

L'errore di posizione riportato è la norma 3D tra la camera e la posa ideale; in simulazione c'è anche l'errore rispetto al ground truth.

---

## 7. Inseguimento di un marker in movimento

```bash
# 1. simulazione con il mondo semplice
ros2 launch agricultural_robot ur_sim_control.launch.py \
  initial_joint_controller:=forward_position_controller \
  world_file:=$(ros2 pkg prefix agricultural_robot)/share/agricultural_robot/worlds/default.sdf
# 2. CLIK
ros2 launch agricultural_robot clik.launch.py
# 3. porta la camera davanti al marker (si ferma da solo)
ros2 run agricultural_robot tracking_start.py --ros-args -p use_sim_time:=true
# 4. controlla che il marker sia visto
ros2 topic echo /aruco/markers --once
# 5. tracking (solo inseguimento)  /  con cartello in moto (valutazione)
ros2 launch agricultural_robot tracking.launch.py
ros2 launch agricultural_robot tracking.launch.py move:=true
```

- `marker_tracker.py` filtra la stima (passa-basso, zona morta, anticipo sulla velocità) e pubblica l'obiettivo; `tracking_guard.py` controlla portata,
  singolarità, collisioni e salti di ramo prima di inoltrarlo al CLIK (`guard:=false` per escluderlo).
- Frequenza del cartello: `freq` in `config/tracking.yaml` (0,05 / 0,10 / 0,15 Hz). Ogni prova dura circa 65 s e scrive CSV e riepilogo in `tracking_results/`.
- Con `move:=true` il servizio `ign service` `set_pose` deve esistere: `ign service -l | grep set_pose`.

---

## 8. URSim e robot reale

Qui il CLIK non parla con Gazebo ma con il **driver ufficiale** `ur_robot_driver`. Servono quattro finestre: host (URSim), browser (PolyScope) e tre terminali nel container.

**Host**

```bash
./start_ursim.sh -m ur5e          # poi apri http://127.0.0.1:6080/vnc.html (PolyScope)
docker ps                          # tesi_container attivo? altrimenti: docker start tesi_container
```

**PolyScope:** Power on → Start → modalità Normal. Programma: `MoveJ` sopra `External Control` (Host IP `192.168.56.1`, porta `50002`). Non premere play ancora.

**Container, T1 — driver**

```bash
source /opt/ros/humble/setup.bash && source ~/ros2_ws/install/setup.bash
ros2 launch ur_robot_driver ur_control.launch.py ur_type:=ur5e robot_ip:=192.168.56.101 launch_rviz:=true \
  description_package:=agricultural_robot description_file:=ur5e_zed2.urdf.xacro \
  initial_joint_controller:=forward_position_controller
```

**PolyScope:** play (nel log: `Robot connected to reverse interface. Ready to receive control commands.`).

**Container, T3 — verifica**

```bash
ros2 control list_controllers | grep -E "forward_position|scaled_joint"   # forward_position active, scaled_joint inactive
ros2 run tf2_ros tf2_echo base_link zed_left_camera_frame_optical
```

**Container, T2 — CLIK per il robot reale** (parametri diversi dalla simulazione)

```bash
ros2 run agricultural_robot clik_node --ros-args --params-file ~/ros2_ws/src/agricultural_robot/config/clik_real.yaml
```

Controllo finale: `ros2 topic hz /forward_position_controller/commands` (~200 Hz) e `ros2 topic echo /clik/error --once` (errori ≈ 0, `w` ≈ 0,082 alla posa di partenza). Il robot non deve muoversi.

### Perché `clik_real.yaml` è diverso

| Parametro | Sim | Reale | Motivo |
|---|---|---|---|
| `gate_on_program_running` | false | true | finché il programma External Control non gira, il CLIK segue la posa **misurata** e pubblica quella: niente salto, niente errore *External Control speed limit* dopo un `Move` fatto da PolyScope |
| `divergence_threshold` | 0 (spento) | 0,1 rad | se `|q_CLIK − q_misurato|` supera la soglia (stop di protezione, robot in ritardo) il CLIK si riallinea alla posa misurata e annulla l'obiettivo |
| `use_speed_scaling` | – | true | lo slider di PolyScope rallenta anche il tempo del CLIK |
| `joint_lower/upper_limits`, `joint_limit_margin` | ±2π | limiti del robot | il CLIK si ferma sulla posa misurata se un giunto entra nel margine verso il limite |
| `max_lin_vel`, `max_joint_vel`, ... | – | ridotti per i primi test | prima messa in servizio |

### Spegnimento (in ordine)

`Ctrl+C` su `clik_node` → stop del programma in PolyScope → `Ctrl+C` sul driver → ferma URSim → `docker commit tesi_container tesi_ros2_humble` se hai modificato il container.
Se riavvii solo il CLIK basta rilanciare T2; se riavvii il driver, premi di nuovo play e poi rilancia il CLIK.

> **Attenzione.** Il CLIK invia posizioni assolute senza un anello sui giunti misurati: le protezioni (gate, divergenza, limiti) sono necessarie ma **non sostituiscono**
> lo stop di protezione, i piani di sicurezza e l'arresto di emergenza del UR5e. Prima volta sul robot reale: slider basso, velocità ridotte, mano sull'arresto.

---

## 9. Modo giunti del CLIK (opzionale)

> Funzione aggiunta dopo l'ultimo commit stabile (`pre-joint-mode`). Da compilare e provare prima in simulazione.

Invece di un obiettivo cartesiano si può dare un obiettivo **nello spazio dei giunti**: quintico sincronizzato in `q` e PD per giunto,
`q̈ = q̈_d + K_D(q̇_d − q̇) + K_P(q_d − q)`, con le stesse saturazioni, gli stessi limiti, gate e protezioni di divergenza. Niente Jacobiana né DLS: nessuna
singolarità e nessun salto di ramo IK, il percorso è esattamente quello pianificato (es. da `select_config`).

```bash
# 6 valori [rad] nell'ordine di controller_joints:
# shoulder_pan, shoulder_lift, elbow, wrist_1, wrist_2, wrist_3
ros2 topic pub --once /clik/joint_target std_msgs/msg/Float64MultiArray "{data: [0.0, -1.57, 1.57, -1.57, -1.57, 0.0]}"
```

| Parametro | Default | Effetto |
|---|---|---|
| `kp_joint`, `kd_joint` | 100, 20 | guadagni del PD per giunto (critico) |
| `joint_move_vel` | 0,5 rad/s | velocità media per la durata del quintico (picco 1,875×) |
| `joint_feedback` | false | `true`: l'errore del PD usa i giunti **misurati** (`q_meas` da `/joint_states`) invece dello stato interno |

- Un obiettivo con valori non finiti, fuori dai limiti (con margine) o a programma fermo (gate) viene rifiutato.
- Un messaggio su `/clik/target_pose` o `/clik/track_pose` riporta il CLIK in modo cartesiano partendo dallo stato attuale.
- Nell'ispezione: `use_joint_mode: true` in `inspection.yaml` fa pubblicare a `_dispatch` la configurazione scelta di ogni tappa su `/clik/joint_target`
  (altrimenti la posa cartesiana come prima). L'arrivo si controlla ancora con la posa della camera.
- Con `joint_feedback: true` si aggiunge una correzione sopra l'anello di posizione già presente nel controller del robot: parti con `false`.
- Nel modo giunti non ci sono controlli di collisione nel CLIK: il percorso va verificato prima (lo fa l'ispezione).

---

## 10. Test e strumenti di diagnosi

```

Monitor utili (terminale T3):

```bash
ros2 topic echo /clik/error --field data                       # data[6] pos, data[7] ori, data[8] w (tenere > 0.03)
ros2 run rqt_plot rqt_plot /forward_position_controller/commands/data[0] /joint_states/position[0]   # comando vs misura
ros2 topic echo /speed_scaling_state_broadcaster/speed_scaling --once                                 # slider (%)
ros2 topic hz /aruco/markers                                   # frequenza di rilevamento
python3 agricultural_robot/scripts/prova_arresto.py            # distanza di arresto in Gazebo
```

---

## 11. Risultati e dati

Valori di simulazione (Gazebo), da leggere come limite inferiore rispetto al robot reale (camera ideale, senza rumore né distorsione).

- **Ispezione, 4 marker:** tutti fotografati, errore di posizione ≈ 1–7 mm e normale ≈ 0,2–0,7° rispetto al ground truth, circa 200–250 s per corsa;
  il 203 e il 204 si mappano ma restano fuori portata nel mondo `multi_marker.sdf`.
- **Tracking:** con il cartello a 3 cm/s l'errore rms della camera è di pochi mm; cresce linearmente con la velocità (ritardo 2v/ω); i CSV sono in `tracking_results/`.
- **Distanza di arresto:** 4,6–11,5 mm a ≤ 152 mm/s in Gazebo (da rimisurare sul robot reale).
- **Frequenza camera:** `update_rate` 10 Hz (≈ 8–11 immagini/s simulate), margine ≈ 1,7× sul minimo richiesto (5 immagini/s).

I dati grezzi (foto, `rapporto.csv`, `diagnosi_normale.csv`, CSV di tracking) sono nelle cartelle `inspection_results/` e `tracking_results/`.

---



---

## 14. Crediti e licenze

- Modello UR5e e launch derivati da `ur_description` e `ur_simulation_gz` (Universal Robots, BSD-3).
- Descrizione della ZED derivata da `zed_description` (Stereolabs, Apache-2.0).
- Riferimento teorico del CLIK: Siciliano, Sciavicco, Villani, Oriolo, *Robotics: Modelling, Planning and Control*, cap. 3.
- Autore: Antonio Maiello — tesi su UR5e + ZED 2i + ArUco + CLIK.
