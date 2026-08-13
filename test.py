import joblib

model = joblib.load("svm_csi_distance_model.pkl")

print(model.classes_)
print(model.n_support_)