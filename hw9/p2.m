clear; close all; format LONG

%%

A = [5.0 4.0; 4.0 5.0];
b = [0.6; 0.3];
phi = @(X1, X2) 0.5*(A(1,1)*X1.^2 + A(1,2)*X1.*X2 + A(2,1)*X1.*X2 + A(2,2)*X2.^2) ...
    - (b(1)*X1 + b(2)*X2);

% Create grid
x1 = linspace(-4, 4, 200);
x2 = linspace(-4, 4, 200);
[X1, X2] = meshgrid(x1, x2);

% Draw level sets
figure('Units', 'inches', 'Position', [1 1 10 10]);
[C, h] = contour(X1, X2, phi(X1, X2), [1 2 3 4 5 6], 'r');
clabel(C, h, 'FontSize', 8);
title('Level Sets of phi');
xlabel('x1');
ylabel('x2');
axis equal; grid on;

%% comparison

x0 = [5; 1]; tol = 1E-14;
[X_sd, res_sd] = sd_local(A,b,x0,tol);
[X_cg, res_cg] = cg_local(A,b,x0,tol);
fprintf('SD: N = %d iterations\n', size(X_sd, 2) - 1);
fprintf('CG: N = %d iterations\n', size(X_cg, 2) - 1);

% Grid that contains x0, and contour levels from the minimum up to phi(x0)
[G1, G2] = meshgrid(linspace(-2,6,400), linspace(-4,4,400));
PHI = phi(G1, G2);
xstar = A\b;
phimin = phi(xstar(1), xstar(2));
s = linspace(0, sqrt(phi(x0(1), x0(2)) - phimin), 16);
levels = phimin + s(2:end).^2;

% Steepest descent
figure;
contour(G1, G2, PHI, levels);
hold on;
plot(xstar(1), xstar(2), 'p', 'MarkerSize', 14, 'MarkerFaceColor', 'r', 'MarkerEdgeColor', 'k');
plot(X_sd(1,:), X_sd(2,:), 'ko-', 'MarkerFaceColor', 'k', 'MarkerSize', 4, 'LineWidth', 1.2);
hold off;
title(sprintf('Steepest descent, x_0 = (5, 1), N = %d', size(X_sd, 2)-1));
xlabel('x1'); ylabel('x2');
axis equal tight; grid on;

% Conjugate gradient
figure;
contour(G1, G2, PHI, levels);
hold on;
plot(xstar(1), xstar(2), 'p', 'MarkerSize', 14, 'MarkerFaceColor', 'r', 'MarkerEdgeColor', 'k');
plot(X_cg(1,:), X_cg(2,:), 'ko-', 'MarkerFaceColor', 'k', 'MarkerSize', 4, 'LineWidth', 1.2);
hold off;
title(sprintf('Conjugate gradient, x_0 = (5, 1), N = %d', size(X_cg, 2)-1));
xlabel('x1'); ylabel('x2');
axis equal tight; grid on;

%% component-wise errors
sd_err = abs(X_sd - xstar);
cg_err = abs(X_cg - xstar);

% Steepest descent
figure;
k = 0:size(sd_err, 2) - 1;
semilogy(k, sd_err(1,:), 'o-', k, sd_err(2,:), 's-', 'MarkerSize', 4, 'LineWidth', 1.2);
xlabel('Iteration'); ylabel('|x_k^{(i)} - x_i^*|');
title('SD error');
legend('x_1', 'x_2');
grid on;

% Conjugate gradient
figure;
k = 0:size(cg_err, 2) - 1;
semilogy(k, cg_err(1,:), 'o-', k, cg_err(2,:), 's-', 'MarkerSize', 4, 'LineWidth', 1.2);
xlabel('Iteration'); ylabel('|x_k^{(i)} - x_i^*|');
title('CG error');
legend('x_1', 'x_2');
xticks(k); grid on;

%% steepest descent

function [X,res] = sd_local(A,b,x0,tol)
x = x0;
r = A*x - b;
X=x;
res = norm(r);
while res(end) > tol*res(1)
    alpha = (r'*r)/(r'*A*r);
    x = x - alpha*r;
    r = A*x - b;
    X(:,end+1) = x;
    res(end+1) = norm(r);
end
end

%% conjugate gradient

function [X, res] = cg_local(A, b, x0, tol)
% maxit = 10*numel(b);
x = x0;
r = A*x - b;
p = -r;
X = x;
% r0norm = norm(r);
res = norm(r);
% eta = 1;
% while eta(end) > tol && numel(eta) <= maxit
while res(end) > tol*res(1)
    Ap = A*p;
    rr = r'*r;
    alpha = rr/(p'*Ap);
    x = x + alpha*p;
    r = r + alpha*Ap;
    beta = (r'*r)/rr;
    p = -r + beta*p;
    % eta(end+1) = norm(r)/r0norm;
    X(:, end+1) = x;
    res(end+1) = norm(r);
end
end