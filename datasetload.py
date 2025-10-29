from sklearn.datasets import fetch_lfw_people

# 这行代码会自动下载并解压 LFW 数据集
lfw = fetch_lfw_people(min_faces_per_person=0, resize=1.0, data_home="./data")

print("✅ LFW 数据集下载完成！")
print("📁 数据存放路径：", lfw.data.shape)
print("📁 实际保存目录：", lfw.home)
