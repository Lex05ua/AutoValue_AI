import pandas as pd
from sklearn.tree import DecisionTreeRegressor
import matplotlib.pyplot as plt
from sklearn import tree

data = pd.read_csv('cars_data.csv')

X = data[['year', 'mileage', 'engine_power']]
y = data['price']

model = DecisionTreeRegressor(max_depth=3)

model.fit(X, y)

def predict_price(year, mileage, power):
    input_data = pd.DataFrame([[year, mileage, power]],
                              columns=['year', 'mileage', 'engine_power'])
    prediction = model.predict(input_data)
    return round(prediction[0], 2)

plt.figure(figsize=(12,8))
tree.plot_tree(model, feature_names=['Year', 'Mileage', 'Power'], filled=True)
plt.savefig('decision_tree1.png')
print("AI Model trained! Decision Tree visualization saved as 'decision_tree1.png'")

if __name__ == "__main__":
    print("--- Car Price AI Predictor ---")
    y = int(input("Enter year: "))
    m = int(input("Enter mileage: "))
    p = int(input("Enter engine power: "))
    #test_car = predict_price(2017, 80000, 140)
    result = predict_price(y, m, p)
    print(f"\n🤖 AI Prediction: The estimated price is €{result}")