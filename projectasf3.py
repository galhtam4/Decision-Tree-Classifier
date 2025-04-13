# <<-- Analisis Sistem Fisis -->>
import pandas as pd
import numpy as np
import graphviz
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.tree import export_graphviz
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.linear_model import LinearRegression
import os

# <<-- Data -->>
data = pd.read_csv('hujan_banjir.csv')
print(data.head())
os.environ["PATH"] += os.pathsep + "C:\\Program Files\\Graphviz\\bin"

# <<-- Masukkan dan Keluaran -->>
X = data[['curah_hujan_norm']]  # Masukkan
y = data['banjir']              # Keluaran

x_reg = np.array(data['curah_hujan_norm']).reshape(-1, 1)
y_reg = np.array(data['banjir'])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Jumlah Data Training: {len(X_train)}")
print(f"Jumlah Data Test: {len(X_test)}")

# <<-- Model dan Pelatihan -->>
model = DecisionTreeClassifier()
model.fit(X_train, y_train)

lin_reg = LinearRegression()
lin_reg.fit(x_reg, y_reg)
y_pred_reg = lin_reg.predict(x_reg)

# <<-- Prediksi dan Evaluasi -->>
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f'Akurasi: {accuracy * 100:.2f}%')
print(classification_report(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))

# <<-- Plotting -->>

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Tidak Banjir', 'Banjir'], yticklabels=['Tidak Banjir', 'Banjir'])
plt.xlabel('Prediksi')
plt.ylabel('Aktual')
plt.title('Matriks Hubungan')
plt.show()

try:
    dot_data = export_graphviz(model, out_file=None, feature_names=['curah_hujan_norm'], class_names=['Tidak Banjir', 'Banjir'],
                               filled=True, rounded=True, special_characters=True)
    graph = graphviz.Source(dot_data)
    graph_path = "decision_tree"
    graph.render(graph_path)
    graph.view()
except graphviz.ExecutableNotFound:
    print("Graphviz tidak ditemukan, pastikan sudah diinstal dan path sudah dikonfigurasi dengan benar.")
except Exception as e:
    print(f"Terjadi kesalahan pada Graphviz: {e}")

plt.figure(figsize=(6, 4))
plt.scatter(data['curah_hujan_norm'], data['banjir'], color='blue', label='Data Aslie')
plt.plot(data['curah_hujan_norm'], y_pred_reg, color='red', label='Regresi')

plt.xlabel('Curah Hujan')
plt.ylabel('Kemungkinan Banjir')
plt.title('Curah Hujan dengan Banjir')
plt.legend()
plt.show()


