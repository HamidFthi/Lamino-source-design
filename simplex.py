import torch
def proj_simplex_q(x, q, flag_stor):
    
    x = torch.clip(x, min=0.0, max=1.0)

    def numerical_derivative(f, x, eps=1e-6):
        """
        Numerically approximate the derivative of function f at point x.
        """
        x1 = x + eps
        x2 = x - eps
        return (f(x1) - f(x2)) / (2 * eps)

    def newton_solver(mu_init, x, q, tol=1e-3, max_iter=1000):
        mu = mu_init
        
        f_root = lambda mu: torch.sum(torch.clip(x - mu, 0.0, 1.0)) - q

        for _ in range(max_iter):
            f_val = f_root(mu)
            f_prime = numerical_derivative(f_root, mu)
            
            if f_prime == 0:
                print("Derivative is zero. No solution found.")
                return None
            
            mu_next = mu - f_val / f_prime
            
            if torch.abs(mu - mu_next) < tol:
                return mu_next
            
            mu = mu_next
        
        print("Maximum iterations reached. No solution found.")
        return None

    # Example usage
    mu_init = torch.tensor(0.02, device='cuda')
    mu_final = newton_solver(mu_init, x, q)
    if mu_final == None:
        mu_final = torch.tensor(0)
    x = torch.clip(x-mu_final, min=0.0, max=1.0)        

    return x
