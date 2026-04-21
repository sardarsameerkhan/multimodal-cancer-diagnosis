from ultralytics import YOLO

def main():
    model = YOLO("yolov8n.pt")  
    model.train(
        data="../../data/esophageal/imaging/data.yaml",
        epochs=20,
        batch=16,
        imgsz=640,
        name="yolov8n_cancer"
    )

if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    main()

