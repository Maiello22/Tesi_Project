// Nodo ROS 2 per il CLIK del secondo ordine dell'UR5e.
//
// Ingressi
//   /robot_description  (std_msgs/String, transient local)  -> catena KDL base_link -> tip_link
//   /joint_states       (sensor_msgs/JointState)            -> stato iniziale e retroazione
//   /clik/target_pose   (geometry_msgs/PoseStamped)         -> obiettivo PUNTO-PUNTO (quintico),
//                                                              in qualunque frame TF
//   /clik/track_pose    (geometry_msgs/PoseStamped)         -> obiettivo in INSEGUIMENTO (filtro
//                                                              del 2o ordine), flusso continuo
//
// La modalita' la decide l'ultimo topic su cui e' arrivato un obiettivo: un messaggio su
// /clik/track_pose passa all'inseguimento (senza salti), uno su /clik/target_pose torna al
// punto-punto. La legge di controllo e' la stessa nelle due modalita'.
//
// Uscite
//   /forward_position_controller/commands  oppure  /forward_velocity_controller/commands
//   /clik/error         (std_msgs/Float64MultiArray)  [ex ey ez eox eoy eoz |e_p| |e_o| w]
//   /clik/current_pose  (geometry_msgs/PoseStamped)   posa raggiunta (FK dello stato CLIK)
//   /clik/desired_pose  (geometry_msgs/PoseStamped)   riferimento istantaneo (quintico o filtro)

#include <algorithm>
#include <chrono>
#include <cmath>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <geometry_msgs/msg/pose_stamped.hpp>
#include <kdl/tree.hpp>
#include <kdl_parser/kdl_parser.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/float64.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>
#include <std_msgs/msg/string.hpp>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>

#include "agricultural_robot/clik_core.hpp"

using namespace std::chrono_literals;
using agricultural_robot::ClikController;
using agricultural_robot::ClikParams;

class ClikNode : public rclcpp::Node
{
public:
  ClikNode()
  : Node("clik_node")
  {
    base_link_ = declare_parameter<std::string>("base_link", "base_link");
    tip_link_ = declare_parameter<std::string>("tip_link", "zed_left_camera_frame_optical");
    rate_ = declare_parameter<double>("control_rate", 200.0);
    command_interface_ = declare_parameter<std::string>("command_interface", "position");
    vel_fb_gain_ = declare_parameter<double>("velocity_feedback_gain", 5.0);
    controller_joints_ = declare_parameter<std::vector<std::string>>(
      "controller_joints",
      {"shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
        "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"});

    p_.kp_pos = declare_parameter<double>("kp_pos", p_.kp_pos);
    p_.kp_ori = declare_parameter<double>("kp_ori", p_.kp_ori);
    p_.kd_pos = declare_parameter<double>("kd_pos", p_.kd_pos);
    p_.kd_ori = declare_parameter<double>("kd_ori", p_.kd_ori);
    p_.lambda_max = declare_parameter<double>("lambda_max", p_.lambda_max);
    p_.w_threshold = declare_parameter<double>("manipulability_threshold", p_.w_threshold);
    p_.max_joint_vel = declare_parameter<double>("max_joint_vel", p_.max_joint_vel);
    p_.max_joint_acc = declare_parameter<double>("max_joint_acc", p_.max_joint_acc);
    p_.max_lin_vel = declare_parameter<double>("max_lin_vel", p_.max_lin_vel);
    p_.max_ang_vel = declare_parameter<double>("max_ang_vel", p_.max_ang_vel);
    p_.min_duration = declare_parameter<double>("min_duration", p_.min_duration);
    p_.max_pos_error = declare_parameter<double>("max_pos_error", p_.max_pos_error);
    p_.max_ori_error = declare_parameter<double>("max_ori_error", p_.max_ori_error);
    p_.kd_null = declare_parameter<double>("kd_null", p_.kd_null);
    p_.track_omega = declare_parameter<double>("track_omega", p_.track_omega);
    p_.track_max_lin_acc = declare_parameter<double>("track_max_lin_acc", p_.track_max_lin_acc);
    p_.track_max_ang_acc = declare_parameter<double>("track_max_ang_acc", p_.track_max_ang_acc);
    shoulder_height_ = declare_parameter<double>("shoulder_height", 0.1625);
    max_reach_ = declare_parameter<double>("max_reach", 0.95);
    // Robot reale: lo slider di velocita' di PolyScope rallenta il robot ma non il CLIK.
    // Il driver pubblica il fattore in percentuale (0-100): il tempo del CLIK avanza di dt * fattore.
    // In simulazione il topic non esiste e il fattore resta 1.
    use_speed_scaling_ = declare_parameter<bool>("use_speed_scaling", true);

    // Protezioni del robot reale (il CLIK integra il proprio stato e non guarda se il robot lo segue).
    //  - divergence_threshold [rad]: se |q_CLIK - q_misurato| supera la soglia (protective stop,
    //    External Control fermo, robot in ritardo) il CLIK si riporta sullo stato misurato e l'obiettivo
    //    in corso viene annullato. 0 = spento (default, per Gazebo).
    //  - limiti dei giunti con margine: il CLIK si ferma sullo stato misurato se un giunto entra nel
    //    margine muovendosi verso il limite (si puo' sempre uscire dal margine). I limiti vanno nello
    //    stesso ordine di controller_joints e coincidere con quelli della sicurezza del robot.
    divergence_thr_ = declare_parameter<double>("divergence_threshold", 0.0);
    use_joint_limits_ = declare_parameter<bool>("use_joint_limits", true);
    limit_margin_ = declare_parameter<double>("joint_limit_margin", 0.1);
    q_lo_ = declare_parameter<std::vector<double>>(
      "joint_lower_limits", std::vector<double>(controller_joints_.size(), -6.2832));
    q_hi_ = declare_parameter<std::vector<double>>(
      "joint_upper_limits", std::vector<double>(controller_joints_.size(), 6.2832));
    if (q_lo_.size() != controller_joints_.size() || q_hi_.size() != controller_joints_.size()) {
      RCLCPP_WARN(get_logger(),
        "joint_lower_limits/joint_upper_limits: servono %zu valori ciascuno, uso +-2pi",
        controller_joints_.size());
      q_lo_.assign(controller_joints_.size(), -6.2832);
      q_hi_.assign(controller_joints_.size(), 6.2832);
    }

    const std::string cmd_topic = command_interface_ == "velocity" ?
      "/forward_velocity_controller/commands" : "/forward_position_controller/commands";
    cmd_pub_ = create_publisher<std_msgs::msg::Float64MultiArray>(cmd_topic, 10);
    err_pub_ = create_publisher<std_msgs::msg::Float64MultiArray>("/clik/error", 10);
    cur_pub_ = create_publisher<geometry_msgs::msg::PoseStamped>("/clik/current_pose", 10);
    des_pub_ = create_publisher<geometry_msgs::msg::PoseStamped>("/clik/desired_pose", 10);

    tf_buffer_ = std::make_unique<tf2_ros::Buffer>(get_clock());
    tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);

    desc_sub_ = create_subscription<std_msgs::msg::String>(
      "/robot_description", rclcpp::QoS(1).transient_local(),
      [this](std_msgs::msg::String::SharedPtr msg) {onDescription(msg->data);});
    js_sub_ = create_subscription<sensor_msgs::msg::JointState>(
      "/joint_states", rclcpp::SensorDataQoS(),
      [this](sensor_msgs::msg::JointState::SharedPtr msg) {onJointState(*msg);});
    target_sub_ = create_subscription<geometry_msgs::msg::PoseStamped>(
      "/clik/target_pose", 10,
      [this](geometry_msgs::msg::PoseStamped::SharedPtr msg) {onTarget(*msg);});
    // coda corta: in inseguimento conta solo l'obiettivo piu' recente
    track_sub_ = create_subscription<geometry_msgs::msg::PoseStamped>(
      "/clik/track_pose", 1,
      [this](geometry_msgs::msg::PoseStamped::SharedPtr msg) {onTrack(*msg);});

    if (use_speed_scaling_) {
      scale_sub_ = create_subscription<std_msgs::msg::Float64>(
        "/speed_scaling_state_broadcaster/speed_scaling", 10,
        [this](std_msgs::msg::Float64::SharedPtr msg) {
          speed_scale_ = std::clamp(msg->data / 100.0, 0.0, 1.0);
        });
    }

    // Gate sul programma del robot (solo robot reale / URSim). Finche' il programma External Control non e' in
    // esecuzione il robot non esegue i comandi: il CLIK resta agganciato alla posa MISURATA e pubblica quella,
    // cosi' al via del programma il primo comando coincide con la posizione reale (niente salto, niente
    // "External Control speed limit"). Il topic e' RELIABLE + TRANSIENT_LOCAL: l'ultimo valore arriva
    // anche a un nodo avviato dopo. In Gazebo il topic non esiste: lasciare gate_on_program_running = false.
    gate_ = declare_parameter<bool>("gate_on_program_running", false);
    program_topic_ = declare_parameter<std::string>(
      "program_running_topic", "/io_and_status_controller/robot_program_running");
    if (gate_) {
      prog_sub_ = create_subscription<std_msgs::msg::Bool>(
        program_topic_, rclcpp::QoS(1).reliable().transient_local(),
        [this](std_msgs::msg::Bool::SharedPtr m) {
          if (m->data != running_) {
            RCLCPP_INFO(get_logger(), "Programma del robot %s",
              m->data ? "IN ESECUZIONE: il CLIK parte dalla posa misurata" :
              "FERMO: il CLIK segue la posa misurata");
          }
          running_ = m->data;
        });
      RCLCPP_INFO(get_logger(), "Gate sul programma attivo (%s)", program_topic_.c_str());
    }

    // Timer sul clock del nodo: con use_sim_time segue il tempo di Gazebo
    timer_ = rclcpp::create_timer(
      this, get_clock(), rclcpp::Duration::from_seconds(1.0 / rate_),
      [this]() {controlLoop();});

    RCLCPP_INFO(
      get_logger(), "CLIK 2o ordine: %s -> %s, %.0f Hz, comando in %s su %s",
      base_link_.c_str(), tip_link_.c_str(), rate_, command_interface_.c_str(), cmd_topic.c_str());
    RCLCPP_INFO(
      get_logger(), "Obiettivi: punto-punto su /clik/target_pose, inseguimento su /clik/track_pose "
      "(w = %.1f rad/s)", p_.track_omega);
  }

private:
  void onDescription(const std::string & urdf)
  {
    if (clik_) {return;}
    KDL::Tree tree;
    if (!kdl_parser::treeFromString(urdf, tree)) {
      RCLCPP_ERROR(get_logger(), "Impossibile costruire l'albero KDL dal robot_description");
      return;
    }
    KDL::Chain chain;
    if (!tree.getChain(base_link_, tip_link_, chain)) {
      RCLCPP_ERROR(get_logger(), "Catena %s -> %s non trovata", base_link_.c_str(), tip_link_.c_str());
      return;
    }
    chain_joints_.clear();
    for (const auto & seg : chain.segments) {
      if (seg.getJoint().getType() != KDL::Joint::None) {
        chain_joints_.push_back(seg.getJoint().getName());
      }
    }
    clik_ = std::make_unique<ClikController>(chain, p_);
    RCLCPP_INFO(get_logger(), "Catena KDL pronta: %u giunti, %u segmenti",
      chain.getNrOfJoints(), chain.getNrOfSegments());
  }

  void onJointState(const sensor_msgs::msg::JointState & msg)
  {
    for (size_t i = 0; i < msg.name.size() && i < msg.position.size(); ++i) {
      joint_pos_[msg.name[i]] = msg.position[i];
    }
    have_js_ = true;
  }

  bool measuredState(Eigen::VectorXd & q) const
  {
    q.resize(chain_joints_.size());
    for (size_t i = 0; i < chain_joints_.size(); ++i) {
      auto it = joint_pos_.find(chain_joints_[i]);
      if (it == joint_pos_.end()) {return false;}
      q(i) = it->second;
    }
    return true;
  }

  // Converte un obiettivo in un KDL::Frame nel frame base della catena.
  // wait = true: TF all'istante del messaggio, aspettando fino a 0.2 s (punto-punto, messaggi rari).
  // wait = false: TF piu' recente, senza attese (inseguimento: un'attesa a ogni messaggio
  // bloccherebbe il ciclo di controllo; il nodo di inseguimento pubblica gia' in base_link).
  std::optional<KDL::Frame> toBaseFrame(const geometry_msgs::msg::PoseStamped & msg, bool wait)
  {
    geometry_msgs::msg::PoseStamped in_base;
    if (msg.header.frame_id.empty() || msg.header.frame_id == base_link_) {
      in_base = msg;
    } else {
      try {
        if (wait) {
          in_base = tf_buffer_->transform(msg, base_link_, tf2::durationFromSec(0.2));
        } else {
          geometry_msgs::msg::PoseStamped latest = msg;
          latest.header.stamp = rclcpp::Time(0, 0, get_clock()->get_clock_type());
          in_base = tf_buffer_->transform(latest, base_link_);
        }
      } catch (const tf2::TransformException & ex) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
          "Obiettivo non trasformabile in %s: %s", base_link_.c_str(), ex.what());
        return std::nullopt;
      }
    }
    const auto & p = in_base.pose.position;
    const auto & o = in_base.pose.orientation;
    // KDL::Rotation::Quaternion non normalizza: un quaternione approssimato (norma != 1)
    // ha prodotto una rotazione di 180 gradi pianificata. Lo normalizzo qui, e rifiuto
    // un quaternione nullo.
    const double n = std::sqrt(o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w);
    if (!(n > 1e-6)) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
        "Obiettivo con quaternione nullo: ignorato");
      return std::nullopt;
    }
    return KDL::Frame(
      KDL::Rotation::Quaternion(o.x / n, o.y / n, o.z / n, o.w / n), KDL::Vector(p.x, p.y, p.z));
  }

  // Controllo di raggiungibilita': distanza dalla spalla (asse shoulder_lift)
  double reachOf(const KDL::Frame & target) const
  {
    return (target.p - KDL::Vector(0.0, 0.0, shoulder_height_)).Norm();
  }

  void onTarget(const geometry_msgs::msg::PoseStamped & msg)
  {
    if (!clik_ || !clik_->initialized()) {
      RCLCPP_WARN(get_logger(), "Obiettivo ignorato: CLIK non ancora inizializzato");
      return;
    }
    const auto target = toBaseFrame(msg, true);
    if (!target) {return;}

    const double reach = reachOf(*target);
    if (reach > max_reach_) {
      RCLCPP_WARN(get_logger(),
        "Obiettivo rifiutato: a %.3f m dalla spalla, oltre il limite di %.3f m "
        "(braccio troppo disteso / singolarita'). Avvicina il marker o riduci la distanza.",
        reach, max_reach_);
      return;
    }
    if (clik_->tracking()) {
      RCLCPP_INFO(get_logger(), "Fine inseguimento: torno alla modalita' punto-punto");
    }
    clik_->setTarget(*target);
    const auto & p = target->p;
    RCLCPP_INFO(get_logger(), "Nuovo obiettivo in %s: [%.3f %.3f %.3f], %.3f m dalla spalla, durata %.2f s",
      base_link_.c_str(), p.x(), p.y(), p.z(), reach, clik_->duration());
  }

  void onTrack(const geometry_msgs::msg::PoseStamped & msg)
  {
    if (!clik_ || !clik_->initialized()) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
        "Obiettivo di inseguimento ignorato: CLIK non ancora inizializzato");
      return;
    }
    const auto target = toBaseFrame(msg, false);
    if (!target) {return;}

    // Fuori portata: si scarta solo questo campione e si continua a inseguire l'ultimo valido
    // (il braccio si ferma sul bordo della zona raggiungibile invece di distendersi).
    const double reach = reachOf(*target);
    if (reach > max_reach_) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
        "Inseguimento: obiettivo a %.3f m dalla spalla, oltre %.3f m: tengo l'ultimo valido",
        reach, max_reach_);
      return;
    }
    if (clik_->setTrackTarget(*target)) {
      RCLCPP_INFO(get_logger(), "Modalita' inseguimento attiva (w = %.1f rad/s, ritardo a regime 2v/w)",
        p_.track_omega);
    }
  }

  void controlLoop()
  {
    if (!clik_ || !have_js_) {
      RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 5000,
        "In attesa di robot_description e joint_states...");
      return;
    }
    Eigen::VectorXd q_meas;
    if (!measuredState(q_meas)) {return;}

    // Programma del robot fermo: il CLIK segue la posa misurata, l'obiettivo e' annullato e il comando
    // pubblicato e' la posa reale (vedi gate_on_program_running).
    if (gate_ && !running_) {
      clik_->reset(q_meas);
      last_time_ = get_clock()->now();
      publishCommand(q_meas);
      return;
    }

    const rclcpp::Time now = get_clock()->now();
    if (!clik_->initialized()) {
      clik_->reset(q_meas);
      last_time_ = now;
      RCLCPP_INFO(get_logger(), "CLIK inizializzato sulla posa attuale: mantengo la posizione");
      return;
    }

    double dt = (now - last_time_).seconds();
    last_time_ = now;
    if (dt <= 0.0) {return;}               // clock fermo (simulazione in pausa)
    dt = std::min(dt, 5.0 / rate_);        // evita passi enormi dopo una pausa
    dt *= speed_scale_;                    // slider del robot: il tempo del CLIK rallenta con lui
    if (dt < 1e-9) {                       // robot fermo (scala 0): mantengo l'ultimo comando
      publishCommand(q_meas);
      publishDiagnostics(now);
      return;
    }

    if (!clik_->step(dt)) {
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 2000, "Passo CLIK non valido");
      return;
    }

    if (safetyViolation(q_meas)) {return;}   // CLIK riportato sullo stato misurato: nessun comando in questo ciclo

    publishCommand(q_meas);
    publishDiagnostics(now);
  }

  // Protezioni: limiti dei giunti con margine e divergenza dallo stato misurato. Se una scatta,
  // il CLIK riparte dalla posa misurata (obiettivo annullato) e il ciclo non pubblica comandi.
  bool safetyViolation(const Eigen::VectorXd & q_meas)
  {
    const Eigen::VectorXd q = clik_->q();
    if (q.size() != q_meas.size()) {return false;}

    if (use_joint_limits_) {
      for (size_t j = 0; j < controller_joints_.size(); ++j) {
        for (size_t i = 0; i < chain_joints_.size(); ++i) {
          if (chain_joints_[i] != controller_joints_[j]) {continue;}
          const double lo = q_lo_[j] + limit_margin_, hi = q_hi_[j] - limit_margin_;
          // scatta solo se il comando va OLTRE il margine e verso l'esterno rispetto al robot:
          // dentro il margine ci si puo' sempre muovere verso l'interno
          if ((q(i) > hi && q(i) > q_meas(i)) || (q(i) < lo && q(i) < q_meas(i))) {
            RCLCPP_ERROR(get_logger(),
              "Giunto %s al limite (q = %.3f rad, ammesso [%.3f, %.3f]): CLIK fermato sulla posa "
              "misurata, obiettivo annullato", controller_joints_[j].c_str(), q(i), lo, hi);
            clik_->reset(q_meas);
            return true;
          }
        }
      }
    }

    if (divergence_thr_ > 0.0) {
      Eigen::Index idx = 0;
      const double dmax = (q - q_meas).cwiseAbs().maxCoeff(&idx);
      if (dmax > divergence_thr_) {
        RCLCPP_ERROR(get_logger(),
          "Il robot non segue il comando: scarto %.3f rad sul giunto %s (soglia %.3f). CLIK riportato "
          "sulla posa misurata, obiettivo annullato: riinvia l'obiettivo quando il robot e' pronto",
          dmax, chain_joints_[idx].c_str(), divergence_thr_);
        clik_->reset(q_meas);
        return true;
      }
    }
    return false;
  }

  void publishCommand(const Eigen::VectorXd & q_meas)
  {
    const Eigen::VectorXd q = clik_->q();
    const Eigen::VectorXd qd = clik_->qd();
    std_msgs::msg::Float64MultiArray cmd;
    cmd.data.resize(controller_joints_.size(), 0.0);
    for (size_t j = 0; j < controller_joints_.size(); ++j) {
      for (size_t i = 0; i < chain_joints_.size(); ++i) {
        if (chain_joints_[i] != controller_joints_[j]) {continue;}
        cmd.data[j] = command_interface_ == "velocity" ?
          qd(i) + vel_fb_gain_ * (q(i) - q_meas(i)) :  // velocita' + correzione di deriva
          q(i);
      }
    }
    cmd_pub_->publish(cmd);
  }

  void publishDiagnostics(const rclcpp::Time & stamp)
  {
    const auto & e = clik_->error();
    std_msgs::msg::Float64MultiArray err;
    err.data = {e(0), e(1), e(2), e(3), e(4), e(5),
      e.head<3>().norm(), e.tail<3>().norm(), clik_->manipulability()};
    err_pub_->publish(err);
    cur_pub_->publish(toPose(clik_->currentPose(), stamp));
    des_pub_->publish(toPose(clik_->desiredPose(), stamp));
  }

  geometry_msgs::msg::PoseStamped toPose(const KDL::Frame & f, const rclcpp::Time & stamp) const
  {
    geometry_msgs::msg::PoseStamped ps;
    ps.header.stamp = stamp;
    ps.header.frame_id = base_link_;
    ps.pose.position.x = f.p.x();
    ps.pose.position.y = f.p.y();
    ps.pose.position.z = f.p.z();
    f.M.GetQuaternion(
      ps.pose.orientation.x, ps.pose.orientation.y, ps.pose.orientation.z, ps.pose.orientation.w);
    return ps;
  }

  // Parametri
  std::string base_link_, tip_link_, command_interface_;
  double rate_, vel_fb_gain_, shoulder_height_, max_reach_;
  std::vector<std::string> controller_joints_;
  ClikParams p_;

  // Stato
  std::unique_ptr<ClikController> clik_;
  std::vector<std::string> chain_joints_;
  std::map<std::string, double> joint_pos_;
  bool have_js_ = false;
  rclcpp::Time last_time_;

  // ROS
  rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr cmd_pub_, err_pub_;
  rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr cur_pub_, des_pub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr desc_sub_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr js_sub_;
  rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr target_sub_, track_sub_;
  rclcpp::Subscription<std_msgs::msg::Float64>::SharedPtr scale_sub_;
  bool use_speed_scaling_ = true;
  double divergence_thr_ = 0.0, limit_margin_ = 0.1;
  bool use_joint_limits_ = true;
  std::vector<double> q_lo_, q_hi_;
  bool gate_ = false, running_ = false;
  std::string program_topic_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr prog_sub_;
  double speed_scale_ = 1.0;   // 0..1, dallo slider di PolyScope (driver UR)
  std::unique_ptr<tf2_ros::Buffer> tf_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> tf_listener_;
  rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<ClikNode>());
  rclcpp::shutdown();
  return 0;
}