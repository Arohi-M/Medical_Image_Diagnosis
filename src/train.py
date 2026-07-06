from src.data_loader import train_dataset, val_dataset, test_dataset
from src.model import model
history = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=10
)
test_loss, test_accuracy = model.evaluate(test_dataset)


model.save("models/pneumonia_cnn.keras")

print("Training completed successfully!")
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")
