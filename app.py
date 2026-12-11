import math
import os
import tempfile
import math
from pathlib import Path

import cv2
import mediapipe as mp
import streamlit as st
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# app.py를 기준으로 모델 파일 위치를 정합니다.
PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = (
    PROJECT_DIR / "models" / "pose_landmarker_lite.task"
)

# 몸통, 팔, 다리를 연결할 관절 번호입니다.
BODY_CONNECTIONS = [
    (11, 12),
    (11, 13), (13, 15),
    (12, 14), (14, 16),
    (11, 23), (12, 24),
    (23, 24),
    (23, 25), (25, 27),
    (24, 26), (26, 28),
    (27, 29), (29, 31), (27, 31),
    (28, 30), (30, 32), (28, 32),
]


def draw_pose(image_rgb, landmarks):
    """관절 좌표를 이미지 위에 점과 선으로 표시합니다."""
    output = image_rgb.copy()
    height, width = output.shape[:2]
    points = {}

    for index, landmark in enumerate(landmarks):
        # 잘 보이지 않는 관절은 표시하지 않습니다.
        if landmark.visibility < 0.5:
            continue

        x = int(landmark.x * width)
        y = int(landmark.y * height)

        if 0 <= x < width and 0 <= y < height:
            points[index] = (x, y)

    # 연결할 두 관절이 모두 보일 때만 선을 그립니다.
    for start, end in BODY_CONNECTIONS:
        if start in points and end in points:
            cv2.line(
                output,
                points[start],
                points[end],
                (0, 255, 0),
                3,
            )

    # 관절 위치에 점을 그립니다.
    for point in points.values():
        cv2.circle(
            output,
            point,
            5,
            (255, 80, 80),
            -1,
        )

    return output

def calculate_knee_angle(hip, knee, ankle, width, height):
    knee_x_px = knee.x * width
    knee_y_px = knee.y * height
    hip_x_px=hip.x*width                         
    hip_y_px = hip.y * height
    ankle_x_px=ankle.x*width
    ankle_y_px=ankle.y*height
    hip_dx=hip_x_px-knee_x_px
    hip_dy=hip_y_px-knee_y_px
    ankle_dx=ankle_x_px-knee_x_px
    ankle_dy=ankle_y_px-knee_y_px
    hip_length = (hip_dx ** 2 + hip_dy ** 2) ** 0.5
    ankle_length = (ankle_dx ** 2 + ankle_dy ** 2) ** 0.5
    dot_product=((hip_dx * ankle_dx)+(hip_dy * ankle_dy)) 
    length_product=(hip_length * ankle_length)
    if length_product == 0:
        return None
    cos_angle = dot_product / length_product
    cos_angle = max(-1, min(1,cos_angle))
    angle_rad = math.acos(cos_angle)
    angle_deg = math.degrees(angle_rad)
    return angle_deg


st.set_page_config(
    page_title="스쿼트 자세 분석",
    page_icon="🏋️",
)

st.title("🏋️ 스쿼트 자세 분석 프로그램")

st.info(
    "한 명이 측면에서 운동하는 영상을 올려주세요. "
    "머리부터 발끝까지 화면에 나오도록 촬영해주세요."
)

uploaded_video = st.file_uploader(
    "MP4 영상 선택",
    type=["mp4"],
)

if uploaded_video is None:
    st.write("위 버튼을 눌러 영상을 선택해주세요.")

else:
    video_bytes = uploaded_video.getvalue()
    st.video(video_bytes)

    if st.button("영상 전체 분석"):
        frames_read=0
        angle_records=[]
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as temp_file:
            temp_file.write(video_bytes)
            video_path = temp_file.name
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            st.error("영상을 열 수 없어요.")
        else:
            fps = cap.get(cv2.CAP_PROP_FPS)
            base_options = python.BaseOptions(
                model_asset_buffer=(
                    MODEL_PATH.read_bytes()
                    )
                    )
            options = vision.PoseLandmarkerOptions(
               base_options=base_options,   
               running_mode=vision.RunningMode.VIDEO,
               num_poses=1,)
            with vision.PoseLandmarker.create_from_options(options) as landmarker:
                while True:
                    success, frame = cap.read()
                    if not success:
                        break
                    frames_read += 1
                    if fps > 0:
                        time_seconds = (frames_read - 1) / fps
                        timestamp_ms = int(time_seconds * 1000)
                        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        height, width = frame_rgb.shape[:2]
                        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
                        result = landmarker.detect_for_video(mp_image, timestamp_ms)
                        if result.pose_landmarks:
                            landmarks = result.pose_landmarks[0]
                            hip=landmarks[23]
                            knee=landmarks[25]
                            ankle=landmarks[27]
                            if hip.visibility >= 0.5 and knee.visibility >= 0.5 and ankle.visibility >= 0.5:
                                    angle_deg = calculate_knee_angle(hip, knee, ankle, width, height)
                                    if angle_deg is not None:
                                        hip_vs_knee_px = (hip.y - knee.y) * height
                                        shoulder = landmarks[11]
                                        torso_tilt_deg = None

                                        if shoulder.visibility >= 0.5:
                                            dx = (shoulder.x - hip.x) * width
                                            dy = (shoulder.y - hip.y) * height

                                            if dx != 0 or dy != 0:
                                                torso_tilt_deg = math.degrees(
                                                    math.atan2(abs(dx), abs(dy)))
                            angle_records.append(
    (time_seconds, angle_deg, hip_vs_knee_px, torso_tilt_deg, hip.y * height)
)


            if angle_records:
                has_gone_down = False
                squat_count = 0
                depth_pass_count = 0
                standing_hip_y = None
                summary_slot = st.empty()
                for time_seconds, angle_deg, hip_vs_knee_px, torso_tilt_deg, hip_y_px in angle_records:
                    if not has_gone_down and angle_deg >= 155:
                        standing_hip_y = hip_y_px
                    if angle_deg <= 130 and not has_gone_down:
                        has_gone_down = True
                        rep_start_hip_y = hip_y_px
                        rep_lowest = angle_deg
                        rep_lowest_time = time_seconds
                        rep_hip_gap = hip_vs_knee_px
                        rep_torso_tilt = torso_tilt_deg
                        rep_hip_y = hip_y_px
                    elif has_gone_down:
                        if angle_deg < rep_lowest:
                            rep_lowest = angle_deg
                            rep_lowest_time = time_seconds
                            rep_hip_gap = hip_vs_knee_px
                            rep_torso_tilt = torso_tilt_deg
                            rep_hip_y = hip_y_px

                        if angle_deg >= 155:
                            squat_count += 1
                            rep_hip_drop_px = rep_hip_y - rep_start_hip_y
                            has_gone_down = False  
                        
                            st.write(
                                f"{squat_count}회차 — {'깊이 기준 충족' if rep_lowest <= 100 else '깊이 기준 미충족'} (가장 낮을 때 무릎 각도: {rep_lowest:.1f}°)"
            )

                            if rep_lowest > 100:
                                st.warning(
                                    f"이 앱의 깊이 기준은 무릎 각도 100° 이하예요. "
                                    f"이번에는 가장 낮게 앉았을 때 {rep_lowest:.1f}°로, "
                                    f"기준보다 {rep_lowest - 100:.1f}° 컸어요. "
                                    "다음에는 균형을 유지할 수 있는 범위에서 조금 더 내려가 보세요."
                                )
                            else:
                                depth_pass_count += 1
                                st.success(
                                    f"깊이는 목표에 도달했어요. 이 앱의 기준은 무릎 각도 100° 이하이고, "
                                    f"이번에는 무릎을 {rep_lowest:.1f}°까지 굽혔어요."
                                )

                            if abs(rep_hip_gap) < 1:
                                st.success("골반이 무릎과 거의 같은 높이까지 내려왔어요.")
                            elif rep_hip_gap > 0:
                                st.success("골반이 무릎보다 낮아져서, 무릎 높이까지 내리는 목표를 충족했어요.")
                            else:
                                st.warning("골반이 무릎보다 높았어요. 무릎 높이까지 내리는 게 목표라면, 이번에는 그 높이까지 내려가지 않았어요.")

                            st.info(
                            f"허리 자세 확인: 영상 {rep_lowest_time:.1f}초 부근을 봐 주세요. "
                             "내려가기 직전과 비교해 허리 아래쪽이 둥글게 말리는지 확인해 보세요. "
                             "앱이 허리 굽힘을 자동으로 판정한 것은 아니에요."
                            )
                            with st.expander(f"{squat_count}회차 허리 확인 · {rep_lowest_time:.1f}초 부근"):
                                st.caption(
                                    "내려가기 직전과 비교해 허리 아래쪽이 둥글게 말리는지 확인해 보세요. "
                                    "이 영상은 직접 확인하기 위한 참고용이에요."
                                    )
                                start_sec = max(0, int(rep_lowest_time) - 1)
                                st.video(video_bytes, start_time=start_sec)

                            if standing_hip_y is None:
                                st.write("골반 하강량: 내려가기 전에 서 있는 장면을 찾지 못했어요.")
                            else:
                                hip_drop_px = rep_hip_y - standing_hip_y

                            standing_hip_y = hip_y_px

                            
                summary_slot.markdown(f"### 스쿼트 총 {squat_count}회 · 깊이 기준 충족 {depth_pass_count}회")
                lowest_record = min(angle_records, key=lambda record: record[1])
                st.write(f"가장 작은 무릎 각도: {lowest_record[1]:.1f}°")
                st.write(f"가장 작은 각도가 나온 시점: {lowest_record[0]:.1f}초")




        cap.release()
        os.remove(video_path)


    analysis_seconds = st.number_input("분석할 시간(초)", min_value=0.0, value=2.0)


    if st.button("선택한 장면 관절 분석"):
        if not MODEL_PATH.is_file():
            st.error(
                "모델 파일을 찾지 못했어요. "
                "models 폴더 안에 "
                "pose_landmarker_lite.task 파일이 있는지 확인해주세요."
            )

        else:
            video_path = None
            cap = None

            try:
                # 업로드한 영상을 임시 파일로 저장합니다.
                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".mp4",
                ) as temp_file:
                    temp_file.write(video_bytes)
                    video_path = temp_file.name

                cap = cv2.VideoCapture(video_path)

                if not cap.isOpened():
                    st.error("영상을 열 수 없어요.")

                else:
                    width = int(
                        cap.get(cv2.CAP_PROP_FRAME_WIDTH)
                    )
                    height = int(
                        cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
                    )
                    fps = cap.get(cv2.CAP_PROP_FPS)
                    frame_count = int(
                        cap.get(cv2.CAP_PROP_FRAME_COUNT)
                    )

                    st.subheader("📋 영상 정보")
                    st.write(
                        f"해상도: {width} × {height} 픽셀"
                    )
                    st.write(
                        f"전체 프레임 수: {frame_count}장"
                    )

                    if fps > 0:
                        st.write(
                            f"초당 프레임 수: {fps:.2f} FPS"
                        )

                        if frame_count > 0:
                            duration = frame_count / fps
                            st.write(
                                f"영상 길이: 약 {duration:.1f}초"
                            )

                    # 첫 번째 장면을 가져옵니다.
                    cap.set(cv2.CAP_PROP_POS_MSEC, analysis_seconds* 1000)
                    success, frame = cap.read()

                    if not success:
                        st.error(
                            "선택한 장면을 읽지 못했어요."
                        )

                    else:
                        frame_rgb = cv2.cvtColor(
                            frame,
                            cv2.COLOR_BGR2RGB,
                        )

                        # 모델을 메모리로 읽어옵니다.
                        base_options = python.BaseOptions(
                            model_asset_buffer=(
                                MODEL_PATH.read_bytes()
                            )
                        )

                        # 이번에는 사진 한 장을 분석합니다.
                        options = (
                            vision.PoseLandmarkerOptions(
                                base_options=base_options,
                                running_mode=(
                                    vision.RunningMode.IMAGE
                                ),
                                num_poses=1,
                            )
                        )

                        with st.spinner(
                            "선택한 장면에서 관절을 찾고 있어요..."
                        ):
                            with (
                                vision.PoseLandmarker
                                .create_from_options(options)
                            ) as landmarker:
                                mp_image = mp.Image(
                                    image_format=(
                                        mp.ImageFormat.SRGB
                                    ),
                                    data=frame_rgb,
                                )

                                result = landmarker.detect(
                                    mp_image
                                )

                        st.subheader("🖼️ 선택한 장면 분석 결과")

                        if not result.pose_landmarks:
                            st.image(
                                frame_rgb,
                                caption="영상의 선택한 장면",
                            )
                            st.warning(
                                "선택한 장면에서 사람을 찾지 못했어요. "
                                "선택한 장면에서 전신이 보이는 "
                                "영상으로 시도해주세요."
                            )

                        else:
                            landmarks = (
                                result.pose_landmarks[0]
                            )
                            hip=landmarks[23]
                            knee=landmarks[25]
                            ankle=landmarks[27]
                            knee_visible = knee.visibility >= 0.5
                            hip_visible = hip.visibility >= 0.5
                            ankle_visible = ankle.visibility >= 0.5     
                            if not (knee_visible and hip_visible and ankle_visible):
                                    st.warning("골반, 무릎, 발목 중 잘 보이지 않는 관절이 있어요.")  


                            #st.write(knee.x)
                            #st.write(knee.y)
                            knee_x_px=knee.x*width
                            #st.write(knee_x_px)
                            knee_y_px=knee.y*height
                            #st.write(knee_y_px)
                            hip_x_px=hip.x*width
                            hip_y_px = hip.y * height
                            ankle_x_px=ankle.x*width
                            ankle_y_px=ankle.y*height
                            hip_dx=hip_x_px-knee_x_px
                            hip_dy=hip_y_px-knee_y_px
                            ankle_dx=ankle_x_px-knee_x_px
                            ankle_dy=ankle_y_px-knee_y_px
                            hip_length = (hip_dx ** 2 + hip_dy ** 2) ** 0.5
                            ankle_length = (ankle_dx ** 2 + ankle_dy ** 2) ** 0.5
                            dot_product=((hip_dx * ankle_dx)+(hip_dy * ankle_dy)) 
                            length_product=(hip_length * ankle_length) 
                            angle_from_function =calculate_knee_angle(hip, knee, ankle, width, height)
                            if hip_visible and knee_visible and ankle_visible and angle_from_function is not None:  
                                cos_angle = dot_product / length_product
                                cos_angle = max(-1, min(1,cos_angle))
                                angle_rad = math.acos(cos_angle)
                                angle_deg = math.degrees(angle_rad)
                                st.write(f"무릎 각도: {angle_from_function:.1f}°")






                            annotated_image = draw_pose(
                                frame_rgb,
                                landmarks,
                            )

                            st.image(
                                annotated_image,
                                caption=(
                                    "점은 관절 위치, "
                                    "선은 관절 사이의 연결입니다."
                                ),
                            )

                            st.success(
                                "사람의 관절을 인식했어요!"
                            )

            except Exception as error:
                st.error(
                    f"분석 중 오류가 발생했어요: {error}"
                )

            finally:
                if cap is not None:
                    cap.release()

                if video_path is not None:
                    if os.path.exists(video_path):
                        os.remove(video_path)
