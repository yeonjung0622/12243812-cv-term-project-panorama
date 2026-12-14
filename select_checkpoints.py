import cv2
import json

from pathlib import Path


def select_checkpoints(
        folder="set1_frames",
        filename="checkpoints.json"):

    paths = sorted(
        Path(folder).glob("frame_*.jpg")
    )

    output = Path(filename)

    if output.exists():
        checkpoints = json.loads(
            output.read_text(encoding="utf-8")
        )
    else:
        checkpoints = {}

    window = "Select Checkpoints"

    cv2.namedWindow(
        window, cv2.WINDOW_AUTOSIZE
    )

    for i in range(len(paths)-1):

        pair = f"{i}-{i+1}"

        if pair in checkpoints:
            continue

        img1 = cv2.imread(str(paths[i]))
        img2 = cv2.imread(str(paths[i+1]))

        if img1 is None or img2 is None:
            raise FileNotFoundError("Check image path")

        clicks = []

        def mouse_callback(event, x, y, flags, param):

            if event == cv2.EVENT_LBUTTONDOWN:

                if len(clicks) < 10:
                    clicks.append([x, y])

        cv2.setMouseCallback(
            window, mouse_callback
        )

        print("\nPair:", pair)

        while True:

            side = len(clicks) % 2

            if len(clicks) == 10:
                side = 1

            image = (
                img1 if side == 0 else img2
            ).copy()

            selected = clicks[side::2]

            for k, (x, y) in enumerate(selected):

                cv2.circle(
                    image, (x, y),
                    5, (0, 0, 255), -1
                )

                cv2.putText(
                    image, str(k+1),
                    (x+8, y-8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 0, 255), 2
                )

            if len(clicks) == 10:

                message = "ENTER: Save / U: Undo"

            else:

                message = (
                    f"Frame {i+side} | "
                    f"Point {len(clicks)//2+1}/5"
                )

            cv2.putText(
                image, message, (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 255, 0), 2
            )

            cv2.imshow(window, image)

            key = cv2.waitKey(30) & 0xFF

            # 이전 클릭 취소
            if key == ord("u") and clicks:

                clicks.pop()

            # 프로그램 종료
            elif key == ord("q"):

                cv2.destroyAllWindows()
                return

            # 대응점 저장
            elif key == 13 and len(clicks) == 10:

                checkpoints[pair] = [
                    clicks[k] + clicks[k+1]
                    for k in range(0, 10, 2)
                ]

                output.write_text(
                    json.dumps(
                        checkpoints, indent=4
                    ),
                    encoding="utf-8"
                )

                print("Saved:", pair)

                break

    cv2.destroyAllWindows()

    print("Checkpoints saved:", output)


if __name__ == "__main__":

    select_checkpoints()