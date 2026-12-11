"""Print the command entry points for FoodGuard AI."""


def main() -> None:
    print("FoodGuard AI")
    print("  python -m foodguard.prepare")
    print("  python -m foodguard.train --model custom_cnn")
    print("  python -m foodguard.train --model resnet18")
    print("  python -m foodguard.train --model efficientnet_b0")
    print("  python -m foodguard.evaluate --all")
    print("  python -m foodguard.compare")
    print("  streamlit run app/streamlit_app.py")


if __name__ == "__main__":
    main()
