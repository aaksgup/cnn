import numpy as np
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

# ===================== Utility Functions ===================== #
def relu(x):
    return np.maximum(0, x)

def softmax(x):
    x = x - np.max(x, axis=1, keepdims=True)
    return np.exp(x) / np.sum(np.exp(x), axis=1, keepdims=True)

# ===================== Data Loading ===================== #
def dataloader(train_dataset, test_dataset, batch_size=64):
    train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader

def load_data():
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
    train_dataset = torchvision.datasets.MNIST(root="./data/mnist", train=True, download=True, transform=transform)
    test_dataset = torchvision.datasets.MNIST(root="./data/mnist", train=False, download=True, transform=transform)
    print("Training samples:", len(train_dataset))
    print("Testing samples:", len(test_dataset))
    return dataloader(train_dataset, test_dataset)

# ===================== CNN Structure ===================== #
class CNN:
    def __init__(self, input_size, num_filters, kernel_size, fc_output_size, lr):
        # Person C fills this in
        pass

    def forward(self, x):
        batch_size = x.shape[0]
        
        # Step 1: convolution for each image in batch
        k = self.kernel.shape[0]
        out_size = self.input_size - k + 1
        conv_out = np.zeros((batch_size, out_size, out_size))
        
        for i in range(batch_size):
            for row in range(out_size):
                for col in range(out_size):
                    patch = x[i, row:row+k, col:col+k]
                    conv_out[i, row, col] = np.sum(patch * self.kernel)
        
        # Step 2: ReLU
        relu_out = relu(conv_out)
        
        # Step 3: flatten
        flat = relu_out.reshape(batch_size, -1)
        
        # Step 4: fully connected + softmax
        scores = np.dot(flat, self.W) + self.b
        outputs = softmax(scores)
        
        # save for backprop (Person C needs these)
        self.last_x = x
        self.last_conv_out = conv_out
        self.last_relu_out = relu_out
        self.last_flat = flat
        
        return outputs

    def backward(self, x, y, pred):
        # Person C fills this in
        pass

    def train(self, x, y):
        # Person C fills this in
        pass

# ===================== Training Process ===================== #
def main():
    train_loader, test_loader = load_data()
    
    input_size = 28
    num_epochs = 5
    
    model = CNN(input_size=28, num_filters=1, kernel_size=3, fc_output_size=10, lr=0.01)

    # training loop
    for epoch in range(num_epochs):
        total_loss = 0
        for inputs, labels in train_loader:
            x = inputs.squeeze(1).numpy()  # shape [batch, 28, 28]
            y = labels.numpy()
            loss = model.train(x, y)
            total_loss += loss
        print(f"Epoch {epoch+1}/{num_epochs}, Loss: {total_loss/len(train_loader)}")

    # testing loop
    correct_pred = 0
    total_pred = 0
    for inputs, labels in test_loader:
        x = inputs.squeeze(1).numpy()
        y = labels.numpy()
        pred = model.forward(x)
        predicted_labels = np.argmax(pred, axis=1)
        correct_pred += np.sum(predicted_labels == y)
        total_pred += len(labels)
    
    print(f"Test Accuracy: {correct_pred/total_pred}")

if __name__ == "__main__":
    main()