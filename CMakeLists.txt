cmake_minimum_required(VERSION 3.8)
project(braid_tools)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(builtin_interfaces REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  msg/FlydraObject.msg
  msg/FlydraMainbrainPacket.msg
  msg/FlydraMainbrainSuperPacket.msg
  msg/BraidTrigger.msg
  DEPENDENCIES geometry_msgs builtin_interfaces
)

install(PROGRAMS
  nodes/braid_ros_listener.py
  nodes/braid_emulator.py
  nodes/braid_realtime_plotter.py
  nodes/braid_save_data_to_hdf5.py
  nodes/topic_relay_client.py
  nodes/braid_triggered_video_saver.py
  nodes/braid_trigger_adapter.py
  nodes/braid_pose_tcp_server.py
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY
  launch
  plot_config
  video_config
  DESTINATION share/${PROJECT_NAME}
)

install(FILES
  braid_tools_mapping_rules.yaml
  DESTINATION share/${PROJECT_NAME}
)

ament_export_dependencies(rosidl_default_runtime)

ament_package()
