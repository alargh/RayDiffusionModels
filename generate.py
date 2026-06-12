import argparse
import os
import requests

SERVER = "http://localhost:8000/generate"
OUT_DIR = "04_images/generated"


def generate(class_name: str, n: int = 4, w: float = 1.0) -> str:
    """Send request to Ray Serve and save the returned PNG."""
    os.makedirs(OUT_DIR, exist_ok=True)

    print(f"Requesting {n}x '{class_name}' images (guidance w={w})...")
    response = requests.post(
        SERVER,
        json={"class": class_name, "n": n, "w": w},
        timeout=300,   # diffusion takes time
    )

    if response.status_code != 200:
        print(f"Error: {response.text}")
        return None

    out_path = os.path.join(OUT_DIR, f"{class_name}_n{n}_w{w}.png")
    with open(out_path, "wb") as f:
        f.write(response.content)

    print(f"Saved → {out_path}")
    return out_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--class",  dest="class_name", type=str, default=None)
    parser.add_argument("--n",      type=int,   default=4)
    parser.add_argument("--w",      type=float, default=1.0,
                        help="Guidance weight. Higher = more class-specific. Try 0.5–3.0")
    parser.add_argument("--all",    action="store_true",
                        help="Generate images for all 3 flower classes")
    args = parser.parse_args()

    if args.all:
        for cls in ["daisy", "sunflowers", "roses"]:
            generate(cls, n=args.n, w=args.w)
    elif args.class_name:
        generate(args.class_name, n=args.n, w=args.w)
    else:
        print("Specify --class <name> or --all")
        print("  python generate.py --class roses --n 4")
        print("  python generate.py --all --n 6 --w 1.5")


if __name__ == "__main__":
    main()
