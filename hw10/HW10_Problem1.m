clear; close all; clc;

%% Rosenbrock function, gradient and Hessian

f = @(x) 100*(x(2)-x(1)^2)^2 + (1-x(1))^2;
grad = @(x) [-400*x(1)*(x(2)-x(1)^2) - 2*(1-x(1)); 200*(x(2)-x(1)^2)];
hess = @(x) [1200*x(1)^2 - 400*x(2) + 2, -400*x(1); -400*x(1), 200];
xstar = [1; 1];

%% Parameters
opts.alpha_bar = 1;
opts.rho = 0.5;
opts.c1 = 1e-4;
opts.tol = 1e-10;
opts.max_iter = 100000;

methods = {'SD', 'Newton', 'BFGS'};
names = {'Steepest descent', 'Newton', 'BFGS'};
x0_list = {[1.2; 1.2], [-1.2; 1]};
colors = [0.00 0.45 0.74; 0.85 0.33 0.10; 0.47 0.67 0.19];
markers = {'none', 'o', 's'};

for j = 1:numel(x0_list)
    x0 = x0_list{j};
    fprintf('\n=========== x0 = (%g, %g) ===========\n', x0(1), x0(2));
    fprintf('%-17s %7s %12s %12s %12s %6s\n', 'method', 'iters', ...
            'f(x_k)', '||grad f||', '||x_k - x*||', 'skips');

    res = cell(1, numel(methods));
    for m = 1:numel(methods)
        [X, alphas, info] = line_search_descent(f, grad, hess, x0, methods{m}, opts);
        res{m} = struct('X', X, 'alphas', alphas, 'info', info);
        fprintf('%-17s %7d %12.3e %12.3e %12.3e %6d\n', names{m}, info.iters, ...
                f(X(:,end)), info.gnorm, norm(X(:,end) - xstar), info.nskip);
    end

    figure('Position', [100 100 1200 460]);

    subplot(1, 2, 1);
    for m = 1:numel(methods)
        a = res{m}.alphas;
        k = 0:numel(a)-1;
        if strcmp(methods{m}, 'SD')
            semilogy(k + 1, a, '.', 'Color', colors(m,:), 'MarkerSize', 6);
        else
            semilogy(k + 1, a, '-', 'Color', colors(m,:), 'Marker', markers{m}, ...
                     'MarkerSize', 5, 'LineWidth', 1.1);
        end
        hold on;
    end
    set(gca, 'XScale', 'log');
    ylim([2^-12, 2]);
    grid on;
    xlabel('k + 1');
    ylabel('step length \alpha_k');
    title(sprintf('Step lengths, x_0 = (%g, %g)', x0(1), x0(2)));
    legend(names, 'Location', 'southwest');
    set(gca,'FontSize',18)

    % ---- (2) ||x_k - x*|| versus k on log-log axes -------------------------
    subplot(1, 2, 2);
    for m = 1:numel(methods)
        err = vecnorm(res{m}.X - xstar);
        % err(err == 0) = NaN;
        k = 0:numel(err)-1;
        loglog(k + 1, err, 'Color', colors(m,:), 'Marker', markers{m}, ...
               'MarkerSize', 5, 'LineWidth', 1.1);
        hold on;
    end
    grid on;
    xlabel('k + 1');
    ylabel('||x_k - x^*||');
    title(sprintf('Error, x_0 = (%g, %g)', x0(1), x0(2)));
    legend(names, 'Location', 'southeast');
    set(gca,'FontSize',18)

    print(gcf, '-dpng', '-r150', sprintf('P1_x0_%g_%g.png', x0(1), x0(2)));
end

%% helper functions

function [X, alphas, info] = line_search_descent(f, grad, hess, x0, method, opts)
n = numel(x0);
X = zeros(n, opts.max_iter + 1);
alphas = zeros(1, opts.max_iter);
x = x0(:);
X(:,1) = x;
fx = f(x);
g = grad(x);
H = eye(n); I = eye(n);
nskip = 0; k = 0;

while norm(g) >= opts.tol && k < opts.max_iter
    switch method
        case 'SD'
            p = -g;
        case 'Newton'
            p = -hess(x) \ g;
        case 'BFGS'
            p = -H*g;
    end
    
    [alpha, fnew] = backtracking(f, x, fx, g, p, opts);
    xnew = x + alpha*p;
    gnew = grad(xnew);    

    if strcmp(method, 'BFGS')
        s = xnew - x;   y = gnew - g;   sy = s'*y;
        if sy > 0
            r = 1/sy;
            H = (I - r*(s*y'))*H*(I - r*(y*s')) + r*(s*s');
        else
            nskip = nskip + 1;
        end
    end
    x = xnew;   fx = fnew;   g = gnew;   k = k + 1;
    X(:,k+1) = x;   alphas(k) = alpha;
end

X = X(:, 1:k+1);
alphas = alphas(1:k);
info = struct('iters', k, 'gnorm', norm(g), 'nskip', nskip);

end

function [alpha, falpha] = backtracking(f, x, fx, g, p, opts)
    alpha = opts.alpha_bar;
    slope = g'*p;
    falpha = f(x + alpha*p);
    while falpha > fx + opts.c1*alpha*slope
        alpha = opts.rho*alpha;
        falpha = f(x + alpha*p);
    end
end
