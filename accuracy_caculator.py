from utils.face_recog import *

if __name__ == "__main__":
    # 假设已加载 known_faces
    known_encodings, known_names = load_known_faces("known_faces")  # 你已有函数
    unknown_dir = "unknown_faces"

    accuracy = calculate_accuracy_on_folder(unknown_dir, known_encodings, known_names)
    print('accuracy:'+accuracy)