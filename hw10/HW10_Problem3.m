clear; close all; clc;

%% Load function parameters
ci_list = load('c_data.txt');     % N x 2, row i = c_i'
ai_list = load('a_data.txt');     % N x 1
bi_list = load('b_data.txt');     % N x 1
N = numel(ai_list);

%% (c)(i)  Minimizer x* and Lipschitz constant L
% grad f(x) = (2/N) sum_i M_i (x - c_i) = 0  gives
% x*_1 = sum_i a_i c_i1 / sum_i a_i  and  x*_2 = sum_i b_i c_i2 / sum_i b_i
xstar = [sum(ai_list.*ci_list(:,1)) / sum(ai_list);
         sum(bi_list.*ci_list(:,2)) / sum(bi_list)];
% grad f(x) - grad f(y) = H*(x - y),  H = (2/N)*diag(sum_i a_i, sum_i b_i)
L = 2*max(sum(ai_list), sum(bi_list))/N;        % largest diagonal entry of H
fstar = f(xstar, ci_list, ai_list, bi_list);

fprintf('N = %d\n', N);
fprintf('x*      = (%.8f, %.8f)\n', xstar(1), xstar(2));
fprintf('f(x*)   = %.8f,   ||grad f(x*)|| = %.2e\n', fstar, ...
        norm(df(xstar, ci_list, ai_list, bi_list)));
fprintf('sum(a)  = %.4f,  sum(b) = %.4f\n', sum(ai_list), sum(bi_list));
fprintf('L       = %.6f,   alpha0 = 1/L = %.6f\n', L, 1/L);

%% (c)(ii)-(iii)  SGD experiment
x0          = [1.2; 1.2];
alpha0      = 1.0/L;
maxiter     = 2000;
batch_sizes = [1 5 10 20];
R           = 20;                 % independent realizations per setting

% Mini-batch gradient: (1/numel(idx)) * sum of grad f_i over the index set idx
df_batch = @(x, idx) df(x, ci_list(idx,:), ai_list(idx), bi_list(idx));

rng(660);                         % fix the seed for reproducibility
Egap = zeros(numel(batch_sizes), 2, maxiter + 1);   % (batch, decay+1, k+1)
for ib = 1:numel(batch_sizes)
    for decay = [false, true]
        gaps = zeros(R, maxiter + 1);
        for r = 1:R
            X = SGD(df_batch, x0, alpha0, maxiter, batch_sizes(ib), decay, N);
            gaps(r, :) = f(X, ci_list, ai_list, bi_list) - fstar;
        end
        Egap(ib, decay + 1, :) = sum(gaps, 1) / R;       % Monte Carlo estimate (4)
    end
end

% Summary: plateau value (sum of the gap over the last 500 iterations / 500)
% and the gap at k = maxiter
fprintf('\n%6s | %14s %14s | %14s %14s\n', 'batch', 'fixed: k=2000', ...
        'fixed: plateau', 'decay: k=2000', 'decay: k=200');
for ib = 1:numel(batch_sizes)
    gf = squeeze(Egap(ib, 1, :));   gd = squeeze(Egap(ib, 2, :));
    fprintf('%6d | %14.3e %14.3e | %14.3e %14.3e\n', batch_sizes(ib), ...
            gf(end), sum(gf(end-499:end))/500, gd(end), gd(201));
end

%% (c)(iv)  Plots: one per batch size, fixed vs decaying step size
k = 1:maxiter;                     % k = 0 cannot be shown on a log axis
figure('Position', [100 100 1150 880]);
for ib = 1:numel(batch_sizes)
    subplot(2, 2, ib);
    gf = squeeze(Egap(ib, 1, 2:end));
    gd = squeeze(Egap(ib, 2, 2:end));
    loglog(k, gf, 'Color', [0.00 0.45 0.74], 'LineWidth', 1.2); hold on;
    loglog(k, gd, 'Color', [0.85 0.33 0.10], 'LineWidth', 1.2);
    loglog(k, gd(end)*maxiter./k, 'k--', 'LineWidth', 0.8);    % slope -1 guide
    grid on;
    ylim([1e-5, 5]);                 % same scale in all panels
    xlabel('k');
    ylabel('E[f(x_k) - f(x^*)]');
    title(sprintf('batch size = %d', batch_sizes(ib)));
    legend('fixed', 'decay', ...
           'reference', 'Location', 'southwest');
    set(gca,'FontSize',16)
end
print(gcf, '-dpng', '-r150', 'P3_sgd.png');

%% ===================== local functions =====================
function fval = fi(x, ci, ai, bi)
% f_i at the columns of x (2 x m)
fval = ai*(x(1,:) - ci(1)).^2 + bi*(x(2,:) - ci(2)).^2;
end

function fval = f(x, ci_list, ai_list, bi_list)
% f(x) = (1/N) sum_i f_i(x) at the columns of x (2 x m)
fval = zeros(1, size(x, 2));
for i = 1:numel(ai_list)
    fval = fval + fi(x, ci_list(i,:), ai_list(i), bi_list(i));
end
fval = fval / numel(ai_list);
end

function dfval = dfi(x, ci, ai, bi)
% grad f_i at the columns of x (2 x m)
dfval = [2*ai*(x(1,:) - ci(1));
         2*bi*(x(2,:) - ci(2))];
end

function dfval = df(x, ci_list, ai_list, bi_list)
% grad of (1/n) sum_i f_i over the n parameter sets passed in
dfval = zeros(size(x));
for i = 1:numel(ai_list)
    dfval = dfval + dfi(x, ci_list(i,:), ai_list(i), bi_list(i));
end
dfval = dfval / numel(ai_list);
end

function X = SGD(df, x0, alpha0, maxiter, batch_size, decay, N)
% Mini-batch SGD.  df(x, idx) returns (1/numel(idx)) * sum of grad f_i, i in idx.
% Each iteration draws batch_size distinct indices uniformly from 1..N
% (sampling without replacement) and uses
%     alpha_k = alpha0                 if decay = false
%     alpha_k = alpha0 / (1 + 0.2 k)   if decay = true,   k = 0, 1, ...
% Returns all iterates X(:, k+1) = x_k, k = 0..maxiter (x_0 included).
X = zeros(numel(x0), maxiter + 1);
x = x0(:);
X(:, 1) = x;
for k = 0:maxiter-1
    idx = randperm(N, batch_size);
    if decay
        alpha = alpha0 / (1 + 0.2*k);
    else
        alpha = alpha0;
    end
    x = x - alpha*df(x, idx);
    X(:, k+2) = x;
end
end
