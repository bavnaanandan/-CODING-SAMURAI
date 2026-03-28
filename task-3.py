import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Dataset (Day vs Price)
days = [[1],[2],[3],[4],[5],[6],[7],[8],[9],[10]]
prices = [100,120,130,125,150,170,160,180,200,210]

# Create model
model = LinearRegression()

# Train model
model.fit(days, prices)

# Predict future price (Day 11)
predicted = model.predict([[11]])

print("Predicted price for Day 11:", predicted[0])

# Graph
plt.scatter(days, prices)
plt.plot(days, model.predict(days))
plt.xlabel("Day")
plt.ylabel("Price")
plt.title("Stock Price Prediction")
plt.show()
