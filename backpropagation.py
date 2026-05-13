# Import library
import numpy as np
import matplotlib.pyplot as plt


# Buat kelas Backpropagation
class Backpropagation:

    # Simpan learning rate, epoch, dan target error dalam konstruktor serta inisialisasi bobot dan bias awal random
    def __init__(self, alpha, epoch, target_error):
        self.alpha = alpha
        self.epoch = epoch
        self.target_error = target_error

        self.n_input = 2
        self.n_hidden = 2
        self.n_output = 1

        self.w_hidden = np.random.rand(self.n_input, self.n_hidden)
        self.b_hidden = np.random.rand(1, self.n_hidden)

        self.w_output = np.random.rand(self.n_hidden, self.n_output)
        self.b_output = np.random.rand(1, self.n_output)

    # Fungsi menerapkan fungsi aktivasi sigmoid bipolar atau tanh
    def bi_sigmoid(self, x):
        return np.tanh(x)

    # Fungsi menerapkan turunan fungsi aktivasi sigmoid bipolar atau tanh (asumsi x = output sigmoid bipolar/tanh)
    def deriv_bi_sigmoid(self, x):
        return 1 - x ** 2

    # Fungsi membuat simulasi perbaikan bobot dan bias
    def plot_error(self, x, epoch):
        plt.plot(range(1, epoch + 1), x, linestyle='-', color='b', label='Error')

        final_error = x[-1]
        plt.annotate(
            f'Epoch {epoch}, Error: {final_error:.4f}',
            xy=(epoch, final_error),
            xytext=(epoch - len(x) * 0.2, final_error + 0.05),
            arrowprops=dict(facecolor='black', arrowstyle="->"),
            fontsize=10,
            color='red'
        )

        plt.title('Perbaikan Error Setiap Epoch')
        plt.xlabel('Epoch')
        plt.ylabel('Sum Square Error (SSE)')
        plt.grid(True)
        plt.legend()
        plt.show()

    # Fungsi utama Backpropagation
    def fit(self, X, t):
        errors_per_epoch = []
        # Menyimpan hasil pada hasilBackpropagation.txt
        with open("hasilBackpropagation.txt", "w") as f:
            f.write("Masalah XOR dengan Backpropagation\n")
            f.write("-----------------------------------\n\n")
            f.write(f"Input:\n{X}\n\n")
            f.write(f"Target:\n{t}\n\n")
            f.write(f"Bobot awal hidden layer:\n{self.w_hidden}\n\n")
            f.write(f"Bias awal hidden layer:\n{self.b_hidden}\n\n")
            f.write(f"Bobot output:\n{self.w_output}\n\n")
            f.write(f"Bias awal output layer:\n{self.b_output}\n\n")
            f.write(f"Learning rate: {self.alpha}\n")
            f.write(f"Max epoch: {self.epoch}\n\n")

            # Epoch loop
            for epoch in range(self.epoch):

                total_error = 0
                output = []

                f.write(f"\nEpoch {epoch+1}\n")
                f.write("---------------------------------\n")

                # Data loop
                for xi, target in zip(X, t):

                    # Forward
                    h_in = np.dot(xi, self.w_hidden) + self.b_hidden
                    h = self.bi_sigmoid(h_in)
                    y_in = np.dot(h, self.w_output) + self.b_output
                    y = self.bi_sigmoid(y_in)
                    output.append(y)

                    # Error
                    error = target - y
                    total_error += np.sum(error ** 2)

                    # Backprop Output
                    d_y = error * self.deriv_bi_sigmoid(y)

                    # Backprop Hidden
                    error_h = np.dot(d_y, self.w_output.T)
                    d_h = error_h * self.deriv_bi_sigmoid(h)

                    # Update Output
                    self.w_output += np.dot(h.T, d_y) * self.alpha
                    self.b_output += np.sum(d_y, axis=0, keepdims=True) * self.alpha

                    # Update Hidden
                    self.w_hidden += np.dot(xi.reshape(2, 1), d_h) * self.alpha
                    self.b_hidden += np.sum(d_h, axis=0, keepdims=True) * self.alpha

                # SSE
                sse = total_error / len(X)
                errors_per_epoch.append(sse)
                f.write(f"SSE: {sse}\n")

                # Stop Condition
                if sse < self.target_error or epoch + 1 == self.epoch:

                    f.write("\nSTOP TRAINING\n")
                    f.write(f"Final SSE: {sse}\n")
                    f.write(f"Final hidden weights:\n{self.w_hidden}\n\n")
                    f.write(f"Final output weights:\n{self.w_output}\n")

                    self.plot_error(errors_per_epoch, epoch + 1)
                    break