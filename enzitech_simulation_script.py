import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import kurtosis, skew, norm

# ==========================================
# CONFIGURAÇÃO GERAL
# ==========================================
# Estilo de plotagem para publicação científica (IEEE style)
plt.rcParams.update({
    'font.size': 12,
    'font.family': 'serif',
    'axes.labelsize': 12,
    'axes.titlesize': 14,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.dpi': 300,
    'savefig.dpi': 300
})

# Seed para reprodutibilidade
np.random.seed(42)

# ==========================================
# 1. SIMULAÇÃO DE MONTE CARLO (DATA ENGINE)
# ==========================================
print("Iniciando Simulação de Monte Carlo (N=10.000)...")

N = 10000

# Parâmetros Biológicos (Cheviron et al., 2022)
# Atividade Real da Beta-Glucosidase
mu_theoretical = 150
sigma_theoretical = 40

# Geração da Variável Latente (Ground Truth)
true_activity = np.random.normal(mu_theoretical, sigma_theoretical, N)
# Truncamento físico (atividade não pode ser negativa)
true_activity = np.maximum(true_activity, 10)

# --- Modelo APP (Enzitech) ---
# Apenas erro de ponto flutuante (precisão de máquina)
app_noise = np.random.normal(0, 0.001, N)
app_values = true_activity + app_noise

# --- Modelo MANUAL (Fatores Humanos) ---
# 1. Ruído de Precisão (Leitura/Pipetagem)
manual_precision_noise = np.random.normal(0, 12, N)

# 2. Erros Grosseiros (Gross Errors - Bernoulli Process)
# 5% de chance de erro de cálculo (fator 0.5x, 1.5x ou 2.0x)
gross_error_mask = np.random.random(N) < 0.05
gross_error_factors = np.random.choice([0.5, 1.5, 2.0], N)

manual_values = true_activity + manual_precision_noise
# Aplicando erros grosseiros onde a máscara é True
manual_values[gross_error_mask] *= gross_error_factors[gross_error_mask]

# 3. Fadiga Temporal (Random Walk com Drift)
# Tempo base inicial: 180 segundos
initial_time = 180
# Drift: perda de eficiência de ~0.005s por amostra acumulada + ruído
drift_steps = np.random.normal(0.005, 1.0, N)
time_drift = np.cumsum(drift_steps)
manual_times = initial_time + time_drift
# Tempo do App é constante estocástico (Média 45s, Desvio 2s)
app_times = np.random.normal(45, 2, N)

# Criação do DataFrame
df = pd.DataFrame({
    'Sample_ID': range(1, N + 1),
    'True_Activity': true_activity,
    'App_Value': app_values,
    'Manual_Value': manual_values,
    'App_Error': np.abs(app_values - true_activity),
    'Manual_Error': np.abs(manual_values - true_activity),
    'App_Time': app_times,
    'Manual_Time': manual_times
})

print("Simulação concluída. Gerando gráficos...")

# ==========================================
# 2. GERAÇÃO DOS GRÁFICOS
# ==========================================

# --- GRÁFICO 1: BOXPLOT COMPARATIVO DE ERROS ---
plt.figure(figsize=(8, 6))
# Filtrando outliers extremos APENAS para visualização (para o gráfico não ficar ilegível)
# Mantemos os dados reais para cálculo, mas limitamos o eixo Y no zoom
data_plot = [df['App_Error'], df['Manual_Error']]

plt.boxplot(data_plot, labels=['App Enzitech', 'Método Manual'], 
            patch_artist=True, 
            boxprops=dict(facecolor="lightblue", color="blue"),
            medianprops=dict(color="red"))

plt.title('Comparação de Dispersão do Erro Absoluto')
plt.ylabel('Erro Absoluto ($\mu g$ p-NP $g^{-1} h^{-1}$)')
plt.grid(True, linestyle='--', alpha=0.6)
# Zoom no eixo Y para mostrar a mediana do App (que é quase zero) vs a dispersão manual
plt.ylim(-1, 50) 
plt.text(1.1, 40, 'Obs: Outliers manuais\nextendem-se além de 100', fontsize=9, color='red')

plt.tight_layout()
plt.savefig('boxplot_erro.png')
print("Salvo: boxplot_erro.png")
plt.close()


# --- GRÁFICO 2: CONVERGÊNCIA DA MÉDIA (Lei dos Grandes Números) ---
# Função para calcular média acumulada e IC
def calculate_convergence(data):
    n = np.arange(1, len(data) + 1)
    cum_mean = np.cumsum(data) / n
    cum_std = np.sqrt(pd.Series(data).expanding().var())
    # Margem de erro (95% CI): 1.96 * stderr
    margin = 1.96 * (cum_std / np.sqrt(n))
    return cum_mean, margin

mean_app, margin_app = calculate_convergence(df['App_Value'])
mean_manual, margin_manual = calculate_convergence(df['Manual_Value'])

plt.figure(figsize=(10, 6))
# Plot Manual
plt.plot(mean_manual, label='Média Acumulada (Manual)', color='orange', linewidth=1.5)
plt.fill_between(range(N), mean_manual - margin_manual, mean_manual + margin_manual, 
                 color='orange', alpha=0.2, label='IC 95% (Manual)')

# Plot App
plt.plot(mean_app, label='Média Acumulada (App)', color='blue', linewidth=1.5)
plt.fill_between(range(N), mean_app - margin_app, mean_app + margin_app, 
                 color='blue', alpha=0.3, label='IC 95% (App)')

# Linha Real
plt.axhline(y=np.mean(true_activity), color='green', linestyle='--', linewidth=2, label='Média Verdadeira (População)')

plt.title('Convergência Assintótica dos Estimadores (N=10.000)')
plt.xlabel('Número de Amostras (n)')
plt.ylabel('Atividade Enzimática Média')
plt.legend()
plt.grid(True, alpha=0.5)
plt.ylim(145, 160) # Zoom na convergência
plt.tight_layout()
plt.savefig('convergence_chart.png')
print("Salvo: convergence_chart.png")
plt.close()


# --- GRÁFICO 3: DERIVA TEMPORAL (FADIGA) ---
# Amostra de pontos para o scatter não ficar pesado (1 a cada 10 pontos)
sample_step = 10
subset_df = df.iloc[::sample_step]

plt.figure(figsize=(10, 6))
plt.scatter(subset_df['Sample_ID'], subset_df['Manual_Time'], 
            alpha=0.2, color='orange', s=5, label='Tempo por Amostra (Manual)')

# Regressão Linear para mostrar tendência
z = np.polyfit(df['Sample_ID'], df['Manual_Time'], 1)
p = np.poly1d(z)
plt.plot(df['Sample_ID'], p(df['Sample_ID']), "r--", linewidth=2, 
         label=f'Tendência Linear (Fadiga): slope={z[0]:.4f}')

# Comparação com App
plt.plot(df['Sample_ID'], [np.mean(app_times)]*N, "b-", linewidth=2, label='Média Tempo (App)')

plt.title('Análise de Deriva Temporal: Efeito da Fadiga Cognitiva')
plt.xlabel('Sequência de Execução (Amostra #)')
plt.ylabel('Tempo de Processamento (s)')
plt.legend()
plt.grid(True, alpha=0.5)
plt.tight_layout()
plt.savefig('temporal_drift.png')
print("Salvo: temporal_drift.png")
plt.close()

# ==========================================
# 3. ESTATÍSTICAS DESCRITIVAS (PARA O ARTIGO)
# ==========================================
stats_summary = pd.DataFrame({
    'Média': [df['Manual_Value'].mean(), df['App_Value'].mean(), df['True_Activity'].mean()],
    'Std Dev': [df['Manual_Value'].std(), df['App_Value'].std(), df['True_Activity'].std()],
    'Curtose': [kurtosis(df['Manual_Value']), kurtosis(df['App_Value']), kurtosis(df['True_Activity'])],
    'Assimetria': [skew(df['Manual_Value']), skew(df['App_Value']), skew(df['True_Activity'])]
}, index=['Manual', 'App', 'Real'])

print("\n--- TABELA DE RESULTADOS (LATEX) ---")
print(stats_summary.to_latex(float_format="%.2f"))
