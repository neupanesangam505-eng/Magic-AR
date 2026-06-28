from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np

from config import DETECT_SCALE

WRIST = 0
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_TIP = 12
RING_MCP = 13
RING_TIP = 16
PINKY_MCP = 17
PINKY_TIP = 20

_FINGER_TIPS = (THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP)
_PALM_POINTS = (WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP)

@dataclass
class HandData:

    landmarks: np.ndarray
    palm: np.ndarray
    wrist: np.ndarray
    fingertips: np.ndarray
    direction: np.ndarray
    openness: float
    palm_facing: float
    scale: float
    handedness: str = "Right"

@dataclass
class FrameResult:

    hands: list[HandData] = field(default_factory=list)
    face_center: Optional[np.ndarray] = None

    @property
    def primary_hand(self) -> Optional[HandData]:
        if not self.hands:
            return None
        return max(self.hands, key=lambda h: h.scale)

class Tracker:

    def __init__(self, max_hands: int = 2) -> None:
        self._hands = mp.solutions.hands.Hands(
            model_complexity=0,
            max_num_hands=max_hands,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.5,
        )
        self._face = mp.solutions.face_detection.FaceDetection(
            model_selection=0, min_detection_confidence=0.5
        )

    def process(self, rgb: np.ndarray) -> FrameResult:
        if DETECT_SCALE != 1.0:
            small = cv2.resize(
                rgb, None, fx=DETECT_SCALE, fy=DETECT_SCALE,
                interpolation=cv2.INTER_AREA,
            )
        else:
            small = rgb

        small.flags.writeable = False
        hand_result = self._hands.process(small)
        face_result = self._face.process(small)
        small.flags.writeable = True

        hands: list[HandData] = []
        if hand_result.multi_hand_landmarks:
            handedness = hand_result.multi_handedness or []
            for idx, lm in enumerate(hand_result.multi_hand_landmarks):
                label = "Right"
                if idx < len(handedness):
                    label = handedness[idx].classification[0].label
                hands.append(self._build_hand(lm, label))

        face_center: Optional[np.ndarray] = None
        if face_result.detections:
            box = face_result.detections[0].location_data.relative_bounding_box
            face_center = np.array(
                [box.xmin + box.width * 0.5, box.ymin + box.height * 0.5],
                dtype=np.float32,
            )

        return FrameResult(hands=hands, face_center=face_center)

    def close(self) -> None:
        self._hands.close()
        self._face.close()

    @staticmethod
    def _build_hand(landmark_list, handedness: str) -> HandData:
        pts = np.array(
            [[p.x, p.y, p.z] for p in landmark_list.landmark], dtype=np.float32
        )
        xy = pts[:, :2]

        wrist = xy[WRIST]
        palm = xy[list(_PALM_POINTS)].mean(axis=0)
        fingertips = xy[list(_FINGER_TIPS)]

        scale = float(np.linalg.norm(xy - palm, axis=1).mean()) * 10.0

        direction = xy[MIDDLE_MCP] - wrist
        norm = float(np.linalg.norm(direction))
        direction = direction / norm if norm > 1e-6 else np.array([0.0, -1.0], np.float32)

        openness = Tracker._compute_openness(xy)
        palm_facing = Tracker._compute_palm_facing(pts, handedness)

        return HandData(
            landmarks=pts,
            palm=palm.astype(np.float32),
            wrist=wrist.astype(np.float32),
            fingertips=fingertips.astype(np.float32),
            direction=direction.astype(np.float32),
            openness=openness,
            palm_facing=palm_facing,
            scale=scale,
            handedness=handedness,
        )

    @staticmethod
    def _compute_openness(xy: np.ndarray) -> float:
        palm = xy[list(_PALM_POINTS)].mean(axis=0)
        hand_size = float(np.linalg.norm(xy[MIDDLE_MCP] - xy[WRIST])) + 1e-6
        tip_dist = np.linalg.norm(xy[list(_FINGER_TIPS)] - palm, axis=1).mean()
        return float(np.clip(tip_dist / (hand_size * 2.2), 0.0, 1.0))

    @staticmethod
    def _compute_palm_facing(pts: np.ndarray, handedness: str) -> float:
        wrist = pts[WRIST]
        index = pts[INDEX_MCP]
        pinky = pts[PINKY_MCP]
        v1 = index - wrist
        v2 = pinky - wrist
        normal = np.cross(v1, v2)
        n = float(np.linalg.norm(normal))
        if n < 1e-6:
            return 0.0
        # The camera frame is mirror-flipped, which inverts MediaPipe's
        # handedness label and the normal's sign. Use the magnitude so an open
        # palm reads as "facing" regardless of which hand or how it's labeled.
        return float(np.clip(abs(normal[2]) / n, 0.0, 1.0))
