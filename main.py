from scipy.integrate import simpson
import numpy as np
import matplotlib.pyplot as plt

def U0_1(x):
    return np.sin(np.pi * x)

def U0_2(x):
    return 1-(x-1/2)**4

def U0_3(x):
    return np.sin(8/3 * np.pi * x)

def U0_4(x):
    return np.sin(8 * np.pi * x)

def calculating_potential(U0, N,M=1000):
    xi = np.linspace(0, 1, M)
    eta = np.linspace(0, 1, M)

    XI, ETA = np.meshgrid(xi, eta)
    U = np.zeros_like(XI)

    U0_vals = U0(xi)

    for n in range(1,N+1):
        b = 2.0*simpson(U0_vals*np.sin(n*np.pi*xi), x=xi)

        ratio = np.sinh(n * np.pi * ETA) / np.sinh(n * np.pi)
        U += b * np.sin(n * np.pi * XI) * ratio

    return xi, eta, U

def plot_potential(xi, eta, U, U0):
    fig, ax = plt.subplots(1, 3, figsize=(13, 8))

    ax1 = ax[0]
    ax2 = ax[1]
    ax3 = ax[2]

    im = ax1.imshow(U, cmap='magma', origin='lower', extent=[0, 1, 0, 1], aspect='equal')
    fig.colorbar(im, ax=ax1)
    ax1.set_xlabel(r'$\xi$')
    ax1.set_ylabel(r'$\eta$')
    ax1.set_title(r"$U(\xi,\eta)$")


    ax2.plot(xi, U[-1, :], color="royalblue", label=r"$U(\xi,1)$")
    ax2.plot(xi, U0(xi), "--", color="maroon", label=r"$U_0(\xi)$")

    ax2.set_title("Top boundary check")
    ax2.set_xlabel(r'$\xi$')
    ax2.set_ylabel(r'$U$')
    ax2.grid(alpha=0.3)
    ax2.legend()

    ax3.plot(xi, U[0, :], color="forestgreen", label=r"Bottom ($\eta=0$)")
    ax3.plot(eta, U[:, 0], "--", color="darkorange", label=r"Left ($\xi=0$)")
    ax3.plot(eta, U[:, -1], color="purple", label=r"Right ($\xi=1$)")

    ax3.set_title("Zero boundary check")
    ax3.set_xlabel("Coordinate")
    ax3.set_ylabel(r'$U$')
    ax3.grid(alpha=0.3)
    ax3.legend()

    plt.tight_layout()
    plt.show()


def check_convergence(U0, tol):
    n = 1
    error = tol + 1
    error_list = []
    nmax = 150
    while error > tol and n < nmax:
        xi, eta, U = calculating_potential(U0, n)
        error = np.max(np.abs(U[-1,:]-U0(xi)))
        error_list.append(error)
        n += 1
    n_list = np.arange(1, len(error_list) + 1,1)

    print(f'n = {n} for {U0}')

    return n_list, error_list

def plot_convergence(U0_list):
    N = len(U0_list)
    colors = ['skyblue', 'forestgreen', 'sandybrown', 'tomato', 'cornflowerblue']
    for i in range(N):
        n_list, error_list = check_convergence(U0_list[i], tol=1e-3)
        plt.plot(n_list, error_list, color = colors[i])
        plt.scatter(n_list[-1], error_list[-1], marker='o', s=10, color='midnightblue')
    plt.xlabel("Fourier order")
    plt.ylabel("Error")
    plt.title("Convergence check")
    plt.show()


xi, eta, U = calculating_potential(U0_4, 100)
#plot_potential(xi, eta, U, U0_4)

U_list = [U0_1, U0_2, U0_3, U0_4]
#U_list = [U0_4]
plot_convergence(U_list)

def plot_electrical_field(xi, eta, U):
    XI, ETA = np.meshgrid(xi, eta)
    Uy_grad, Ux_grad = np.gradient(U, xi, eta)
    Ey, Ex = -Uy_grad, -Ux_grad
    plt.contour(U, XI, ETA)
    plt.quiver(XI, ETA, Ey, Ex)
    plt.grid(alpha=0.3)
    plt.show()

#plot_electrical_field(xi, eta, U)