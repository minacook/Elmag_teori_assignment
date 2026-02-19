from scipy.integrate import simpson
import numpy as np
import matplotlib.pyplot as plt

def U0_1(x):
    return np.sin(np.pi * x)

def U0_2(x):
    1-(x-1/2)**4

def calculating_potential(U0, N,M=1000):
    xi = np.linspace(0, 1, M)
    eta = np.linspace(0, 1, M)

    XI, ETA = np.meshgrid(xi, eta)
    U = np.zeros_like(XI)

    U0_vals = U0(xi)

    for n in range(1,N+1):
        b = 2.0*simpson(U0_vals*np.sin(n*np.pi*xi), x=xi)
        U += (b/np.sinh(n*np.pi))*np.sin(n*np.pi*XI)*np.sinh(n*np.pi*ETA)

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


xi, eta, U = calculating_potential(U0_1, 100)
plot_potential(xi, eta, U, U0_1)

