from scipy.integrate import simpson
import numpy as np
import matplotlib.pyplot as plt

def V0(x):
    return np.sin(np.pi * x)

def calculating_potential(V0,L, N,M=1000):
    xi = np.linspace(0, 1, M)
    eta = np.linspace(0, 1, M)

    XI, ETA = np.meshgrid(xi, eta)
    U = np.zeros_like(XI)

    U0_vals = V0(xi*L)

    for n in range(1,N+1):
        b = 2.0*simpson(U0_vals*np.sin(n*np.pi*xi), x=xi)
        U += (b/np.sinh(n*np.pi))*np.sin(n*np.pi*XI)*np.sinh(n*np.pi*ETA)

    return xi, eta, U

def plot_potential(xi, eta, U):

    im = plt.pcolormesh(xi, eta, U, cmap='magma', shading='auto')
    plt.colorbar(im)
    plt.xlabel(r'$\xi$')
    plt.ylabel(r'$\eta$')
    plt.show()

