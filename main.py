import numpy as np
import matplotlib.pyplot as plt
import os

from matplotlib.animation import FuncAnimation


##########
# Methods
##########

class DoublePendulum:
    def __init__(self, m1: float, m2: float,
                 l1: float, l2: float, 
                 h: float, g : float,
                 t_i : float = 0, t_f : float = 60,
                 th1 : float = np.pi/2, w1 : float = 0, 
                 th2 : float = np.pi/2, w2 : float = 0,
                 title : str = "Normal Double Pendulum"
                 ) -> None:
        self.m1 = m1  # mass_1 (kg)
        self.m2 = m2  # mass_2 (kg)
        self.l1 = l1  # length_1 (m)
        self.l2 = l2  # length_2 (m)
        self.g = g    # gravity (kg . m . s^(2))

        self.h = h    # gap (s)
        self.t_i = t_i
        self.t_f = t_f
        self.steps = int((self.t_f - self.t_i) / self.h)

        self.y = np.array([th1, w1, th2, w2])

        self.history = {"t": [], "th1": [], "th2": []}

        self.t_prev = []
        self.y_prev = []
        self.f_prev = []

    def simulate(self, method="AB4", plot=True):
        # initial point (step 0)
        t = self.t_i
        y = self.y.copy()
        f0 = self.rhs(y)

        self._update_history(t, y, f0)

        self.history["t"].append(t)
        self.history["th1"].append(np.degrees(y[0])) # Convert to degree
        self.history["th2"].append(np.degrees(y[2]))

        print(f"-------- h: {self.h} ---------")
        # RK4
        for i in range(1, 4 if self.steps > 3 else self.steps):
            self.step_rk4()   # this updates self.y

            t = self.t_i + i * self.h
            y = self.y.copy()
            f = self.rhs(y)
            self._update_history(t, y, f)

            self.history["t"].append(t)
            self.history["th1"].append(np.degrees(y[0]))
            self.history["th2"].append(np.degrees(y[2]))

            print(f"step: {i} (RK4 start‑up)")
            self.print_status()

        # chosen method 
        for i in range(4, self.steps + 1):
            match (method.upper()):
                case "AB4":
                    self.step_ab4()
                case "AM4":
                    self.step_am4()
                case "PECE":
                    self.step_pece()
                case "RK4":
                    self.step_rk4()
                case _:
                    print(f"INVALID OPTION: ({method.upper()})")
                    return None


            self.history["t"].append(self.t_i + i * self.h)

            self.history["th1"].append(np.degrees(self.y[0]))
            self.history["th2"].append(np.degrees(self.y[2]))


            # Print angle
            print("----------------------------------------------")
            print(f"step: {i} ({method.upper()})")
            print(f"second: {i * self.h}")
            self.print_status()
        if plot:
            # Graph
            th1_wrapped = (np.array(self.history["th1"]) + 180) % 360 - 180
            th2_wrapped = (np.array(self.history["th2"]) + 180) % 360 - 180

            #t_switch = 3 * self.h
            title = f"{method} (h: {self.h})"
            plot_graph(self.history["t"], th1_wrapped, th2_wrapped, title) 
            save_plots(title, f"{method}_h_{self.h}")

    def total_energy(self) -> float: # M_e = K_e + P_e (Mechanical energy)
        th1, w1, th2, w2 = self.y
        m1 = self.m1
        m2 = self.m2
        l1 = self.l1
        l2 = self.l2

        # Kinetic energy K_e = 1/2 . m . v^2
        K_e = 1/2 * m1 * (l1 * w1)**2 \
                + 1/2 * m2 * ((l1 * w1)**2 + (l2 * w2)**2 \
                + 2 * l1 * l2 * w1 * w2 * np.cos(th1 - th2))

        # Potential energy P_e = m . g . h
        P_e = -self.m1 * self.g * self.l1 * np.cos(th1) \
                - self.m2 * self.g * (self.l1 * np.cos(th1) + self.l2 * np.cos(th2))
        M_e = K_e + P_e

        return M_e
    def rhs(self, y):
        th1, w1, th2, w2 = y
        delta = th1 - th2
        D = 2*self.m1 + self.m2 - self.m2*np.cos(2*delta)

        w1p = ((-self.g*(2*self.m1 + self.m2)*np.sin(th1) - self.m2*self.g*np.sin(th1 - 2*th2)
               - 2*self.m2*np.sin(delta)*(w2**2 * self.l2 + w1**2 * self.l1 * np.cos(delta))
               ) / (self.l1*D))

        w2p = (2*np.sin(delta)*(w1**2 * self.l1*(self.m1+ self.m2) + self.g*(self.m1 + self.m2)*np.cos(th1)
                + w2**2 * self.l2*self.m2*np.cos(delta))
                ) / (self.l2*D)
        return np.array([w1, w1p, w2, w2p])

    def precise_solution(self, h = 0.001):
        # 4th-order Runge-kutta step
        steps = int((self.t_f - self.t_i) / h)
        y = np.array([self.y[0], self.y[1], self.y[2], self.y[3]])  # initial state

        for _ in range(steps):
            k1 = self.rhs(y)
            k2 = self.rhs(y + 0.5 * h * k1)
            k3 = self.rhs(y + 0.5 * h * k2)
            k4 = self.rhs(y + h * k3)

            y =  y + (h / 6.0) * (k1 + 2*k2 + 2*k3 + k4)

        return y


    def step_rk4(self) -> None: 
        # 4th-order Runge-kutta step
        k1 = self.rhs(self.y)
        k2 = self.rhs(self.y + 0.5 * self.h * k1)
        k3 = self.rhs(self.y + 0.5 * self.h * k2)
        k4 = self.rhs(self.y + self.h * k3)

        self.y =  self.y + (self.h / 6.0) * (k1 + 2*k2 + 2*k3 + k4)

    
    def step_ab4(self) -> None:
        h = self.h

        f0, f1, f2, f3 = self.f_prev
        y_last = self.y_prev[-1] # last

        # AB4 formula
        y_new = y_last + h/24 * (55*f3 - 59*f2 + 37*f1 - 9*f0)

        t_new = self.t_prev[-1] + h
        f_new = self.rhs(y_new)

        # update the history with the new point
        self._update_history(t_new, y_new, f_new)

        # update the current state
        self.y = y_new

    def step_am4(self):
        max_iter = 5
        tol = 1e-8
        h = self.h

        f0, f1, f2, f3 = self.f_prev # f0 = f_{n-3}, f1 = f_{n-2}, f2 = f_{n-1}, f3 = f_n

        f_n_minus2 = self.f_prev[1]
        f_n_minus1 = self.f_prev[2]
        f_n = self.f_prev[3]

        y_n = self.y_prev[-1] # last
        t_new = self.t_prev[-1] + h

        # Initial guess
        y_guess = y_n + h/24 * (55*f3 - 59*f2 + 37*f1 - 9*f0)

        # f_ab4_weights = 55*f3 - 59*f2 + 37*f1 - 9*f0
        # y_guess = y_n + h/24 * f_ab4_weights

        for _ in range(max_iter):
            f_new = self.rhs(y_guess)
            # AM4 formula
            y_corr = y_n + h/24 * (9*f_new + 19*f_n - 5*f_n_minus1 + f_n_minus2)
            if np.linalg.norm(y_corr - y_guess) < tol:
                break
            y_guess = y_corr

        # Final accepted value
        y_new = y_guess
        f_new = self.rhs(y_new)

        self._update_history(t_new, y_new, f_new)
        self.y = y_new

    def step_pece(self):
        h = self.h
        f0, f1, f2, f3 = self.f_prev
        y_n = self.y_prev[-1]
        t_new = self.t_prev[-1] + h

        # Predict (AB4)
        y_pred = y_n + h/24 * (55*f3 - 59*f2 + 37*f1 - 9*f0)

        # Evaluate at predictor
        f_pred = self.rhs(y_pred)

        # Correct (AM4 f_{n+1})
        y_corr = y_n + h/24 * (9*f_pred + 19*f3 - 5*f2 + f1)

        # Evaluate final slope for next step's history
        f_corr = self.rhs(y_corr)

        self._update_history(t_new, y_corr, f_corr)
        self.y = y_corr

    def _update_history(self, t_new, y_new, f_new):
        self.t_prev.append(t_new)
        self.y_prev.append(y_new.copy())
        self.f_prev.append(f_new.copy())
        # keep only last 4
        if len(self.t_prev) > 4:
            self.t_prev.pop(0)
            self.y_prev.pop(0)
            self.f_prev.pop(0)


    def print_status(self) -> None:
        y = self.y
        print(f"θ1 = {(y[0] / np.pi * 180):.4f}°, θ2 = {(y[2] / np.pi * 180):.4f}°")
        print(f"θ'1 = {(y[1] / np.pi * 180):.4f}°/s, θ'2 = {(y[3] / np.pi * 180):.4f}°/s")
        #print(f"Mechanical energy: {self.total_energy():.6f}")



##########
# outputs
##########

def plot_graph(time_l: list[float], th1_l: "np.ndarray", th2_l: "np.ndarray", title):
    plt.plot(time_l, th1_l, label="θ1")
    plt.plot(time_l, th2_l, label="θ2")

    plt.title(title)
    plt.xlabel("Time (s)")
    plt.ylabel("Angle (degree)")
    plt.legend()

def plot_errors(h_l, errors_ab4, errors_am4, errors_pece):
    os.makedirs("plots", exist_ok=True)

    plt.figure()
    plt.loglog(h_l, errors_ab4, label="AB4")
    plt.loglog(h_l, errors_am4, label="AM4")
    plt.loglog(h_l, errors_pece, label="PECE")
    
    plt.axvline(x=0.025, color='red', linestyle=':', linewidth=1.5, label="AB4 unstable (h: 0.025)")

    plt.xlabel("Step size h")
    plt.ylabel("Global error")
    plt.legend()

    plt.title("Global error vs. step size (h)")
    
    plt.savefig(f"plots/all_errors.pdf")
    plt.show()

def save_plots(title, name, show=False):
    os.makedirs("plots", exist_ok=True)

    plt.title(title)
    plt.savefig(f"plots/{name}.pdf")
    if show:
        plt.show()



def main():
    # --- Parameters ---
    m1, m2 = 1.0, 1.0 # Mass (kg)
    l1, l2 = 1.0, 1.0 # length (m)
    
    g = 9.81 # Gravity (kg . m . s^(-2) or N)
    h_l = [0.1, 0.05, 0.025, 0.0125, 0.00625] # gap (s)
    h_precise = 0.0001 # gap (s)
    
    # -- initial state [theta1, omega1, theta2, omega2
    # th: theta, w: omega
    th1 = np.pi/2 
    w1 = -5.0

    th2 = np.pi/2 + 0.001
    w2 = 0.0

    t_i = 0 # initial time
    t_f = 5 # final time

    pend_precise = DoublePendulum(m1, m2, l1, l2, h_precise, g, t_i, t_f, th1, w1, th2, w2)
    y_ref = pend_precise.precise_solution(h_precise)
    
    errors_ab4 = []
    errors_am4 = []
    errors_pece = []

    for h in h_l:
        pend_ab4 = DoublePendulum(m1, m2, l1, l2, h, g, t_i, t_f, th1, w1, th2, w2)
        pend_ab4.simulate("AB4", False)
        err = np.linalg.norm(pend_ab4.y - y_ref)
        errors_ab4.append(err)
        print(f"h={h:.4f}, error={err:.6e}")

        pend_am4 = DoublePendulum(m1, m2, l1, l2, h, g, t_i, t_f, th1, w1, th2, w2)
        pend_am4.simulate("AM4", False)
        err = np.linalg.norm(pend_am4.y - y_ref)
        errors_am4.append(err)
        print(f"h={h:.4f}, error={err:.6e}")

        pend_pece = DoublePendulum(m1, m2, l1, l2, h, g, t_i, t_f, th1, w1, th2, w2)
        pend_pece.simulate("PECE", False)
        err = np.linalg.norm(pend_pece.y - y_ref)
        errors_pece.append(err)
        print(f"h={h:.4f}, error={err:.6e}")


    plot_errors(h_l, errors_ab4, errors_am4, errors_pece)

if __name__ == "__main__":
    main()
