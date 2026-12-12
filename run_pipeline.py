from src.multi_agent_ds import run


if __name__ == "__main__":
    report = run()
    print("Completed multi-agent Titanic workflow.")
    print(f"Selected model: {report['validation']['selected_model']}")
    print("Artifacts: outputs/")
