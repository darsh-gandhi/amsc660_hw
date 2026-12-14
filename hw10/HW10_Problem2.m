clear; close all; clc;

%% data
data = load('hw10_problem2_data.txt');
t = data(:,1);
y = data(:,2);
fprintf('Loaded m = %d data points, t in [%g, %g]\n', numel(t), t(1), t(end));

%% gauss-newton
theta0 = [0.1; 0.01; 1.0; 0.0; 0.0; 0.0];
[theta, n_iter, gnorm] = Gauss_Newton(theta0, t, y);

names = {'A', 'gamma', 'omega', 'phi', 'C', 'B'};
fprintf('\nGauss-Newton finished after %d iterations, ||grad f|| = %.3e\n', n_iter, gnorm);
for i = 1:6
    fprintf('  %-6s = %12.6f\n', names{i}, theta(i));
end
r = residual(theta, t, y);
fprintf('  f(theta) = 0.5*||r||^2 = %.6f,   RMS residual = %.4f\n', ...
        0.5*(r'*r), sqrt(mean(r.^2)));

th = theta;
if th(3) < 0
    th([1 3 4]) = -th([1 3 4]);
end

if th(1) < 0
    th(1) = -th(1); th(4) = th(4) + pi;
end

th(4) = mod(th(4), 2*pi);
fprintf('\nEquivalent parameters (A > 0, omega > 0, phi in [0, 2*pi)):\n');
for i = 1:6
    fprintf('  %-6s = %12.6f\n', names{i}, th(i));
end
fprintf('  max |y(t;theta) - y(t;theta_equiv)| = %.2e\n', ...
        max(abs(oscillator_model(theta, t) - oscillator_model(th, t))));

%% plot fit vs data
tt = linspace(t(1), t(end), 1000)';
figure%('Position', [100 100 900 450]);
plot(t, y, '.', 'Color', [0.35 0.35 0.35], 'MarkerSize', 9); hold on;
plot(tt, oscillator_model(theta, tt), 'r-', 'LineWidth', 2);
grid on;
xlabel('t');  ylabel('y');
% title('Damped oscillator: data and Gauss-Newton fit');
legend('data', 'model', 'Location', 'northeast');
print(gcf, '-dpng', '-r150', 'P2_fit.png');
set(gca,'FontSize',18)

%% helper funcs
function yhat = oscillator_model(theta, t)
% y(t; theta) = A exp(-gamma t) sin(omega t + phi) + C + B t
A = theta(1); gam = theta(2); om = theta(3); phi = theta(4);
C = theta(5); B = theta(6);

yhat = A*exp(-gam*t).*sin(om*t + phi) + C + B*t;
end

function r = residual(theta, t, y)
r = oscillator_model(theta, t) - y;
end

function J = jacobian(theta, t)
% m x 6 Jacobian of the residual, J(j,i) = d r_j / d theta_i
A = theta(1); gam = theta(2); om = theta(3); phi = theta(4);
E  = exp(-gam*t);
S  = sin(om*t + phi);
Cs = cos(om*t + phi);
J = [ E.*S, ...              % d/dA
     -A*t.*E.*S, ...         % d/dgamma
      A*t.*E.*Cs, ...        % d/domega
      A*E.*Cs, ...           % d/dphi
      ones(size(t)), ...     % d/dC
      t ];                   % d/dB
end

function [theta, k, gnorm] = Gauss_Newton(theta0, t, y)
% Gauss-Newton with backtracking line search.
% Step: (J'J + lambda*I) p = -J'r,  with lambda = 1e-3 to keep the matrix SPD.
alpha_bar = 1;  rho = 0.5;  c1 = 1e-4;
tol = 1e-10;    max_iter = 100;
lambda = 1e-3;

fobj  = @(th) 0.5*sum(residual(th, t, y).^2);
theta = theta0(:);
n = numel(theta);
r = residual(theta, t, y);
J = jacobian(theta, t);
g = J'*r;
fval = 0.5*(r'*r);
k = 0;

fprintf('%5s %12s %22s %12s\n', 'k', 'alpha_k', 'f(theta_k)', '||grad f||');
fprintf('%5d %12s %22.15f %12.3e\n', k, '-', fval, norm(g));
while norm(g) >= tol && k < max_iter
    p = -(J'*J + lambda*eye(n)) \ g;
    alpha = alpha_bar;
    fnew  = fobj(theta + alpha*p);

    while fnew > fval + c1*alpha*(g'*p) && abs(fnew - fval) > 10*eps*abs(fval)
        alpha = rho*alpha;
        fnew  = fobj(theta + alpha*p);
    end
    theta = theta + alpha*p;
    r = residual(theta, t, y);
    J = jacobian(theta, t);
    g = J'*r;
    fval = fnew;
    k = k + 1;
    fprintf('%5d %12.6g %22.15f %12.3e\n', k, alpha, fval, norm(g));
end
gnorm = norm(g);

end
