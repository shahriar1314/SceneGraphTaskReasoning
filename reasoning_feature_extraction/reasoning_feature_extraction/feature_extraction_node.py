#!/usr/bin/env python3
import rclpy
from rclpy.node import Node

from sensor_msgs.msg import Image, CameraInfo
from nav_msgs.msg import Odometry

from cv_bridge import CvBridge
from message_filters import Subscriber, ApproximateTimeSynchronizer

import numpy as np

# YOLOv8
from ultralytics import YOLO


class FeatureExtractionNode(Node):
    def __init__(self):
        super().__init__('feature_extraction_node')

        # Topics / sync
        self.declare_parameter('rgb_topic', '/tesse/left_cam/rgb/image_raw')
        self.declare_parameter('depth_topic', '/tesse/depth_cam/mono/image_raw')
        self.declare_parameter('camera_info_topic', '/tesse/left_cam/camera_info')
        self.declare_parameter('odom_topic', '/tesse/odom')

        self.declare_parameter('sync_queue_size', 50)
        self.declare_parameter('sync_slop_sec', 0.08)
        self.declare_parameter('use_odom', True)

        # Detector params
        self.declare_parameter('enable_detector', True)
        self.declare_parameter('yolo_model', 'yolov8n.pt')  # smallest, fastest
        self.declare_parameter('conf_thres', 0.35)
        self.declare_parameter('iou_thres', 0.5)
        self.declare_parameter('max_det', 50)

        self.rgb_topic = self.get_parameter('rgb_topic').value
        self.depth_topic = self.get_parameter('depth_topic').value
        self.camera_info_topic = self.get_parameter('camera_info_topic').value
        self.odom_topic = self.get_parameter('odom_topic').value

        self.sync_queue_size = int(self.get_parameter('sync_queue_size').value)
        self.sync_slop_sec = float(self.get_parameter('sync_slop_sec').value)
        self.use_odom = bool(self.get_parameter('use_odom').value)

        self.enable_detector = bool(self.get_parameter('enable_detector').value)
        self.yolo_model_name = self.get_parameter('yolo_model').value
        self.conf_thres = float(self.get_parameter('conf_thres').value)
        self.iou_thres = float(self.get_parameter('iou_thres').value)
        self.max_det = int(self.get_parameter('max_det').value)

        self.bridge = CvBridge()
        self.latest_odom = None
        self.frame_count = 0

        # Load detector
        self.detector = None
        if self.enable_detector:
            self.get_logger().info(f"Loading YOLO model: {self.yolo_model_name}")
            self.detector = YOLO(self.yolo_model_name)
            self.get_logger().info("YOLO loaded")

        # Subscribers (sync)
        self.rgb_sub = Subscriber(self, Image, self.rgb_topic)
        self.depth_sub = Subscriber(self, Image, self.depth_topic)
        self.caminfo_sub = Subscriber(self, CameraInfo, self.camera_info_topic)

        self.ts = ApproximateTimeSynchronizer(
            [self.rgb_sub, self.depth_sub, self.caminfo_sub],
            queue_size=self.sync_queue_size,
            slop=self.sync_slop_sec,
            allow_headerless=False
        )
        self.ts.registerCallback(self.synced_callback)

        if self.use_odom:
            self.create_subscription(Odometry, self.odom_topic, self.odom_callback, 50)

        self.get_logger().info("FeatureExtractionNode started")
        self.get_logger().info(f"  rgb_topic   = {self.rgb_topic}")
        self.get_logger().info(f"  depth_topic = {self.depth_topic}")
        self.get_logger().info(f"  caminfo     = {self.camera_info_topic}")
        self.get_logger().info(f"  odom        = {self.odom_topic} (enabled={self.use_odom})")
        self.get_logger().info(f"  detector    = enabled={self.enable_detector}")

    def odom_callback(self, msg: Odometry):
        self.latest_odom = msg

    def synced_callback(self, rgb_msg: Image, depth_msg: Image, caminfo_msg: CameraInfo):
        self.frame_count += 1

        # Stamps
        t_rgb = rgb_msg.header.stamp.sec + rgb_msg.header.stamp.nanosec * 1e-9
        t_depth = depth_msg.header.stamp.sec + depth_msg.header.stamp.nanosec * 1e-9
        dt_ms = abs(t_rgb - t_depth) * 1000.0

        # Convert images
        try:
            # Bag encoding is rgb8; YOLO expects BGR or RGB; ultralytics handles numpy BGR fine
            rgb_cv = self.bridge.imgmsg_to_cv2(rgb_msg, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().error(f"RGB conversion failed: {e}")
            return

        try:
            depth_cv = self.bridge.imgmsg_to_cv2(depth_msg)  # keep native
        except Exception as e:
            self.get_logger().error(f"Depth conversion failed: {e}")
            return

        rgb_h, rgb_w = rgb_cv.shape[:2]
        depth_h, depth_w = depth_cv.shape[:2]

        # Intrinsics
        K = np.array(caminfo_msg.k, dtype=np.float64).reshape(3, 3)
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

        # Odom
        odom_str = "odom: n/a"
        if self.latest_odom is not None:
            o = self.latest_odom.pose.pose.position
            odom_str = f"odom: (x={o.x:.2f}, y={o.y:.2f}, z={o.z:.2f})"

        # Run detector -> (B, S)
        det_summary = "det: off"
        if self.detector is not None:

            results = self.detector.predict(
                source=rgb_cv,
                conf=self.conf_thres,
                iou=self.iou_thres,
                max_det=self.max_det,
                verbose=False
            )[0]

            boxes_xyxy = results.boxes.xyxy.cpu().numpy() if results.boxes is not None else np.zeros((0, 4))
            cls_ids = results.boxes.cls.cpu().numpy().astype(int) if results.boxes is not None else np.zeros((0,), dtype=int)

            names = results.names
            labels = [names[c] if c in names else str(c) for c in cls_ids]

            # Masks (I_seg): shape [N, H, W] as float in [0,1]
            masks = None
            if results.masks is not None and results.masks.data is not None:
                masks = results.masks.data.cpu().numpy()  # (N, H, W)

            det_summary = f"det: {len(labels)} objects"
            if masks is not None:
                det_summary += f", masks: {masks.shape}"
            else:
                det_summary += ", masks: none"

            # results = self.detector.predict(
            #     source=rgb_cv,
            #     conf=self.conf_thres,
            #     iou=self.iou_thres,
            #     max_det=self.max_det,
            #     verbose=False
            # )[0]

            # boxes_xyxy = results.boxes.xyxy.cpu().numpy() if results.boxes is not None else np.zeros((0, 4))
            # cls_ids = results.boxes.cls.cpu().numpy().astype(int) if results.boxes is not None else np.zeros((0,), dtype=int)

            # names = results.names  # dict: cls_id -> label
            # labels = [names[c] if c in names else str(c) for c in cls_ids]

            # # This is your (B, S) output for now:
            # # B = boxes_xyxy, S = labels
            # det_summary = f"det: {len(labels)} objects"
            # if len(labels) > 0:
            #     # print first few
            #     preview = ", ".join(labels[:5])
            #     det_summary += f" [{preview}{'...' if len(labels) > 5 else ''}]"

        self.get_logger().info(
            f"[{self.frame_count:06d}] dt={dt_ms:.1f}ms "
            f"rgb={rgb_w}x{rgb_h} depth={depth_w}x{depth_h} "
            f"fx={fx:.1f} fy={fy:.1f} cx={cx:.1f} cy={cy:.1f} "
            f"{odom_str} {det_summary}"
        )


def main(args=None):
    rclpy.init(args=args)
    node = FeatureExtractionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
