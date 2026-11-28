"""Export trained weights for CPU / edge inference.

Examples:
    python scripts/export.py --weights best.pt --format onnx --dynamic
    python scripts/export.py --weights best.pt --format openvino --int8   # week-2 improvement

--dynamic matters for wide drone frames: a static ONNX model has a fixed 640x640 input, so a 16:9
frame is padded to a square, while PyTorch and a dynamic ONNX model run it at 640x384 (~40 % fewer
pixels). On a Ryzen 5 7530U that made static ONNX slower than PyTorch, and dynamic ONNX the fastest.
"""

import argparse

from ultralytics import YOLO


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", required=True)
    p.add_argument("--format", default="onnx", choices=["onnx", "openvino", "engine", "tflite"])
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--half", action="store_true", help="FP16 (GPU formats only)")
    p.add_argument("--int8", action="store_true", help="INT8 quantisation (calibrates on --data)")
    p.add_argument("--data", default="VisDrone.yaml", help="Calibration data for --int8")
    p.add_argument("--dynamic", action="store_true",
                   help="Dynamic input size (ONNX/OpenVINO), so wide frames are not padded to a square")
    args = p.parse_args()

    model = YOLO(args.weights)
    kwargs = {"format": args.format, "imgsz": args.imgsz, "half": args.half, "dynamic": args.dynamic}
    if args.format == "onnx":
        kwargs["simplify"] = True
    if args.int8:
        kwargs.update(int8=True, data=args.data)
    path = model.export(**kwargs)
    print(f"Exported: {path}")


if __name__ == "__main__":
    main()
