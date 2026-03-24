from src.data.preprocessing import load_data

train_loader, val_loader, test_loader = load_data()

print("Train:", len(train_loader))
print("Val:", len(val_loader))
print("Test:", len(test_loader))