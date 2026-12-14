clear; close all; format LONG

%% part d

n = 50;
[A, b, kappa] = build(n);
x0 = zeros(n, 1);
[x_cg, eta_cg] = cg_local(A, b, x0, 1e-14);
fprintf('(d) n = %d: CG converged in %d iterations\n', n, numel(eta_cg)-1);
fprintf('    final relative residual = %.1e\n', eta_cg(end));
disp('    CG solution x:'); disp(x_cg');

%% part e

omegas = [0.1 0.5 1.0 1.5 1.9];
x_pcg = zeros(n, numel(omegas));
eta_pcg = cell(1, numel(omegas));
for j = 1:numel(omegas)
    M = ssor(A, omegas(j));
    [x_pcg(:, j), eta_pcg{j}] = pcg_local(A, b, x0, M, 1e-14);
    fprintf('(e) omega = %.1f: PCG converged in %2d iterations, ||x_pcg - x_cg||/||x_cg|| = %.1e\n', ...
        omegas(j), numel(eta_pcg{j})-1, norm(x_pcg(:, j) - x_cg)/norm(x_cg));
end

%%

omegas = [0.1 0.5 1.0 1.5 1.9];
for n = [50 100 200]
    [A, b, kappa] = build(n);
    x0 = zeros(n, 1);
    xs = A\b;

    [x, eta] = cg_local(A, b, x0, 1e-14);
    fprintf('n=%d: kappa(A)=%.4e\n', n, kappa);
    fprintf('   CG          : %4d iterations, rel. error %.1e\n', numel(eta)-1, norm(x-xs)/norm(xs));
    figure;
    semilogy(0:numel(eta)-1, max(eta, 1e-16), 'k-', 'LineWidth', 2);
    hold on;
    labels = {'CG'};

    for w = omegas
        [x, eta] = pcg_local(A, b, x0, ssor(A, w), 1e-14);
        fprintf('   PCG w=%-4.1f  : %4d iterations, rel. error %.1e\n', w, numel(eta)-1, norm(x-xs)/norm(xs));
        semilogy(0:numel(eta)-1, eta, 'LineWidth', 1.2);
        labels{end+1} = sprintf('PCG, \\omega = %.1f', w);
    end

    xlabel('iteration k');
    ylabel('\eta_k = ||r_k||_2 / ||r_0||_2');
    title(sprintf('n = %d,  \\kappa(A) = %.3g', n, kappa));
    legend(labels, 'Location', 'best');
    grid on;
    saveas(gcf, sprintf('hw8_n%d.png', n));
end


%% part a
function [A, b, kappa] = build(n)
    e = ones(n-1,1);
    A = 2*eye(n) - diag(e,1) - diag(e,-1);
    b = ones(n,1);
    lam = 2 - 2*cos((1:n)*pi/(n+1));
    kappa = max(lam)/min(lam);
end

%% part b: CG
function [x, eta] = cg_local(A, b, x0, tol)
    maxit = 10*numel(b);
    x = x0;
    r = A*x - b;
    p = -r;
    r0norm = norm(r);
    eta = 1;
    while eta(end) > tol && numel(eta) <= maxit
        Ap = A*p;
        rr = r'*r;
        alpha = rr/(p'*Ap);
        x = x + alpha*p;
        r = r + alpha*Ap;
        beta = (r'*r)/rr;
        p = -r + beta*p;
        eta(end+1) = norm(r)/r0norm;
    end
end

%% part c: PCG
function [x, eta] = pcg_local(A, b, x0, M, tol)
    maxit = 10*numel(b);
    x = x0;
    r = A*x - b;
    y = M\r;
    p = -y;
    r0norm = norm(r);
    eta = 1;
    while eta(end) > tol && numel(eta) <= maxit
        Ap = A*p;
        ry = r'*y;
        alpha = ry/(p'*Ap);
        x = x + alpha*p;
        r = r + alpha*Ap;
        y = M \ r;
        beta = (r'*y) / ry;
        p = -y + beta*p;
        eta(end+1) = norm(r)/r0norm;
    end
end

%% part e: ssor
function M = ssor(A, w)
    D = diag(diag(A));
    L = tril(A, -1);
    DL = D + w*L;
    M = DL * (D\DL')/(w*(2 - w));
end
