# =============================================================================
# PROJET : Classification des régions de Madagascar selon leur développement
# MODÈLE  : Analyse Discriminante Linéaire (LDA)
# DONNÉES : 22 régions de Madagascar — Sources : INSTAT, PNUD, Banque Mondiale
# =============================================================================

# ─────────────────────────────────────────────
# ÉTAPE 1 : Importer les bibliothèques
# ─────────────────────────────────────────────
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

print("=" * 65)
print("  ANALYSE DISCRIMINANTE LINÉAIRE (LDA)")
print("  Classification des 22 régions de Madagascar")
print("  selon leur niveau de développement économique")
print("=" * 65)


# ─────────────────────────────────────────────
# ÉTAPE 2 : Données réelles des 22 régions
# Sources :
#   - IDH : PNUD / Wikipedia (2022)
#   - Taux de pauvreté : INSTAT / Banque Mondiale (2022)
#   - Accès électricité : INSTAT / SEforALL (2022)
#   - Alphabétisation : INSTAT / UNESCO (2021)
# ─────────────────────────────────────────────
print("\n📊 ÉTAPE 2 : Chargement des données réelles...")

data = {
    'region': [
        'Analamanga', 'Diana', 'Sava', 'Alaotra-Mangoro',
        'Analanjirofo', 'Boeny', 'Haute Matsiatra', 'Atsinanana',
        'Itasy', 'Vakinankaratra', 'Amoron\'i Mania', 'Sofia',
        'Bongolava', 'Ihorombe', 'Atsimo-Andrefana',
        'Vatovavy-Fitovinany', 'Melaky', 'Betsiboka',
        'Androy', 'Atsimo-Atsinanana', 'Anosy', 'Menabe'
    ],
    # x1 : IDH 2022 — Source : PNUD / Wikipedia
    'IDH': [
        0.586, 0.553, 0.509, 0.507,
        0.505, 0.500, 0.497, 0.497,
        0.488, 0.487, 0.475, 0.467,
        0.459, 0.450, 0.445,
        0.439, 0.431, 0.425,
        0.412, 0.410, 0.382, 0.382
    ],
    # x2 : Taux de pauvreté (%) — Source : INSTAT / Banque Mondiale
    'taux_pauvrete': [
        42.0, 55.0, 72.0, 68.0,
        74.0, 62.0, 71.0, 73.0,
        75.0, 74.0, 80.0, 82.0,
        81.0, 79.0, 88.0,
        85.0, 84.0, 86.0,
        92.0, 88.0, 91.0, 87.0
    ],
    # x3 : Taux d'accès à l'électricité (%) — Source : INSTAT / SEforALL
    'acces_electricite': [
        68.0, 45.0, 22.0, 18.0,
        15.0, 35.0, 20.0, 18.0,
        16.0, 17.0, 12.0, 10.0,
        11.0, 14.0, 8.0,
        9.0,  7.0,  8.0,
        5.0,  6.0,  7.0,  8.0
    ],
    # x4 : Taux d'alphabétisation (%) — Source : INSTAT / UNESCO
    'alphabetisation': [
        82.0, 74.0, 62.0, 60.0,
        58.0, 65.0, 63.0, 61.0,
        59.0, 60.0, 56.0, 52.0,
        54.0, 55.0, 46.0,
        48.0, 44.0, 47.0,
        38.0, 40.0, 36.0, 42.0
    ]
}

df = pd.DataFrame(data)

# ─────────────────────────────────────────────
# ÉTAPE 3 : Créer les classes Y (3 groupes)
# Basé sur l'IDH :
#   Élevé   : IDH >= 0.550  (Développement Moyen selon PNUD)
#   Moyen   : 0.470 <= IDH < 0.550
#   Faible  : IDH < 0.470
# ─────────────────────────────────────────────
print("\n🎯 ÉTAPE 3 : Création des classes de développement...")

def classer(idh):
    if idh >= 0.550:
        return 'Élevé'
    elif idh >= 0.470:
        return 'Moyen'
    else:
        return 'Faible'

df['classe'] = df['IDH'].apply(classer)

print("\n   Répartition des régions par classe :")
print(df.groupby('classe')['region'].apply(list).to_string())
print(f"\n   Total : {len(df)} régions")
for cls in ['Élevé', 'Moyen', 'Faible']:
    n = (df['classe'] == cls).sum()
    print(f"   - {cls:8s} : {n} régions")


# ─────────────────────────────────────────────
# ÉTAPE 4 : Préparer les données
# ─────────────────────────────────────────────
print("\n⚙️  ÉTAPE 4 : Préparation des données...")

X = df[['IDH', 'taux_pauvrete', 'acces_electricite', 'alphabetisation']]
y = df['classe']

# Normalisation
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Division entraînement / test (70% / 30% car seulement 22 observations)
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.30, random_state=42, stratify=y
)
print(f"   Données entraînement : {len(X_train)} régions")
print(f"   Données test         : {len(X_test)} régions")


# ─────────────────────────────────────────────
# ÉTAPE 5 : Entraîner le modèle LDA
# ─────────────────────────────────────────────
print("\n🤖 ÉTAPE 5 : Entraînement du modèle LDA...")

lda = LinearDiscriminantAnalysis()
lda.fit(X_train, y_train)

print(f"\n   ✅ Nombre d'axes discriminants : {lda.scalings_.shape[1]}")
print(f"   Variance expliquée par axe :")
for i, ratio in enumerate(lda.explained_variance_ratio_):
    print(f"   → Axe LD{i+1} : {ratio*100:.1f}%")


# ─────────────────────────────────────────────
# ÉTAPE 6 : Coefficients des fonctions discriminantes
# ─────────────────────────────────────────────
print("\n📐 ÉTAPE 6 : Fonctions discriminantes calibrées...")

variables = ['IDH', 'Taux pauvreté', 'Accès électricité', 'Alphabétisation']
print("\n   Matrice des coefficients discriminants (axes LD1, LD2) :")
print(f"   {'Variable':<22} {'LD1':>10} {'LD2':>10}")
print("   " + "-"*44)
for var, c1, c2 in zip(variables, lda.scalings_[:,0], lda.scalings_[:,1]):
    print(f"   {var:<22} {c1:>10.4f} {c2:>10.4f}")


# ─────────────────────────────────────────────
# ÉTAPE 7 : Évaluation du modèle
# ─────────────────────────────────────────────
print("\n📈 ÉTAPE 7 : Évaluation du modèle...")

y_pred = lda.predict(X_test)
acc = accuracy_score(y_test, y_pred)
cv_scores = cross_val_score(lda, X_scaled, y, cv=5)

print(f"\n   Précision sur données test   : {acc*100:.1f}%")
print(f"   Validation croisée (5-fold)  : {cv_scores.mean()*100:.1f}% ± {cv_scores.std()*100:.1f}%")
print("\n   Rapport de classification :")
print(classification_report(y_test, y_pred))


# ─────────────────────────────────────────────
# ÉTAPE 8 : Prédiction pour toutes les régions
# ─────────────────────────────────────────────
print("\n🇲🇬 ÉTAPE 8 : Classification de toutes les régions...")

X_all = scaler.transform(X)
df['classe_predite'] = lda.predict(X_all)
df['correct'] = df['classe'] == df['classe_predite']

print(f"\n   {'Région':<25} {'Classe réelle':<15} {'Classe prédite':<15} {'OK?'}")
print("   " + "-"*62)
for _, row in df.iterrows():
    ok = "✅" if row['correct'] else "❌"
    print(f"   {row['region']:<25} {row['classe']:<15} {row['classe_predite']:<15} {ok}")


# ─────────────────────────────────────────────
# ÉTAPE 9 : Graphiques
# ─────────────────────────────────────────────
print("\n📊 ÉTAPE 9 : Génération des graphiques...")

# Projection LDA sur les 2 axes discriminants
X_lda = lda.transform(X_all)
df['LD1'] = X_lda[:, 0]
df['LD2'] = X_lda[:, 1]

couleurs = {'Élevé': '#2ECC71', 'Moyen': '#F39C12', 'Faible': '#E74C3C'}
markers  = {'Élevé': 'o',       'Moyen': 's',        'Faible': '^'}

fig, axes = plt.subplots(2, 2, figsize=(15, 12))
fig.suptitle(
    "Analyse Discriminante Linéaire (LDA)\n"
    "Classification des 22 régions de Madagascar selon le développement économique",
    fontsize=14, fontweight='bold', y=0.98
)

# ── Graphique 1 : Projection LDA ────────────────────────────
ax1 = axes[0, 0]
for cls in ['Élevé', 'Moyen', 'Faible']:
    subset = df[df['classe'] == cls]
    ax1.scatter(subset['LD1'], subset['LD2'],
                c=couleurs[cls], marker=markers[cls],
                s=100, label=cls, edgecolors='black', linewidth=0.5, zorder=5)
    for _, row in subset.iterrows():
        ax1.annotate(row['region'], (row['LD1'], row['LD2']),
                     fontsize=6.5, ha='left', va='bottom',
                     xytext=(4, 4), textcoords='offset points')

var1 = lda.explained_variance_ratio_[0]*100
var2 = lda.explained_variance_ratio_[1]*100
ax1.set_xlabel(f'LD1 ({var1:.1f}% de variance expliquée)', fontsize=10)
ax1.set_ylabel(f'LD2 ({var2:.1f}% de variance expliquée)', fontsize=10)
ax1.set_title('Projection sur les axes discriminants LD1 et LD2', fontsize=11, fontweight='bold')
ax1.legend(fontsize=9, title='Classe', title_fontsize=9)
ax1.grid(True, alpha=0.3)
ax1.axhline(0, color='black', linewidth=0.5)
ax1.axvline(0, color='black', linewidth=0.5)

# ── Graphique 2 : IDH par région ────────────────────────────
ax2 = axes[0, 1]
df_sorted = df.sort_values('IDH', ascending=True)
bar_colors = [couleurs[c] for c in df_sorted['classe']]
bars = ax2.barh(df_sorted['region'], df_sorted['IDH'],
                color=bar_colors, edgecolor='black', linewidth=0.3)
ax2.axvline(x=0.550, color='green',  linestyle='--', linewidth=1.2, label='Seuil Élevé (0.550)')
ax2.axvline(x=0.470, color='orange', linestyle='--', linewidth=1.2, label='Seuil Moyen (0.470)')
ax2.axvline(x=0.487, color='blue',   linestyle=':',  linewidth=1,   label='Moyenne Madagascar (0.487)')
ax2.set_xlabel('IDH 2022', fontsize=10)
ax2.set_title("IDH par région — 22 régions de Madagascar", fontsize=11, fontweight='bold')
ax2.legend(fontsize=8, loc='lower right')
ax2.grid(True, alpha=0.3, axis='x')

# ── Graphique 3 : Matrice de confusion ──────────────────────
ax3 = axes[1, 0]
classes_order = ['Élevé', 'Moyen', 'Faible']
cm = confusion_matrix(y_test, y_pred, labels=classes_order)
sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', ax=ax3,
            xticklabels=classes_order, yticklabels=classes_order,
            linewidths=0.5, linecolor='gray')
ax3.set_xlabel('Classe prédite', fontsize=10)
ax3.set_ylabel('Classe réelle', fontsize=10)
ax3.set_title(f'Matrice de confusion\n(Précision = {acc*100:.1f}%)', fontsize=11, fontweight='bold')

# ── Graphique 4 : Variables discriminantes ──────────────────
ax4 = axes[1, 1]
x_pos = np.arange(len(variables))
ld1_coefs = lda.scalings_[:, 0]
ld2_coefs = lda.scalings_[:, 1]
width = 0.35
bars1 = ax4.bar(x_pos - width/2, ld1_coefs, width,
                label='LD1', color='#3498DB', edgecolor='black', linewidth=0.5)
bars2 = ax4.bar(x_pos + width/2, ld2_coefs, width,
                label='LD2', color='#E67E22', edgecolor='black', linewidth=0.5)
ax4.set_xticks(x_pos)
ax4.set_xticklabels(['IDH', 'Pauvreté', 'Électricité', 'Alphabétisation'], fontsize=9)
ax4.axhline(0, color='black', linewidth=0.8)
ax4.set_ylabel('Coefficient discriminant', fontsize=10)
ax4.set_title('Coefficients des fonctions discriminantes LD1 et LD2\n(Plus la valeur est élevée, plus la variable discrimine)', fontsize=10, fontweight='bold')
ax4.legend(fontsize=9)
ax4.grid(True, alpha=0.3, axis='y')

# Légende globale couleurs
from matplotlib.lines import Line2D
legend_elements = [
    Line2D([0],[0], marker='o', color='w', markerfacecolor='#2ECC71', markersize=10, label='Élevé (IDH ≥ 0.550)'),
    Line2D([0],[0], marker='s', color='w', markerfacecolor='#F39C12', markersize=10, label='Moyen (0.470 ≤ IDH < 0.550)'),
    Line2D([0],[0], marker='^', color='w', markerfacecolor='#E74C3C', markersize=10, label='Faible (IDH < 0.470)'),
]
fig.legend(handles=legend_elements, loc='lower center', ncol=3,
           fontsize=10, title='Classes de développement', title_fontsize=10,
           bbox_to_anchor=(0.5, 0.01))

plt.tight_layout(rect=[0, 0.05, 1, 0.96])
plt.savefig('resultats_lda_madagascar.png', dpi=150, bbox_inches='tight')
plt.savefig('resultats_lda_madagascar.pdf', bbox_inches='tight')
plt.show()
print("   ✅ Graphiques sauvegardés : resultats_lda_madagascar.png")


# ─────────────────────────────────────────────
# ÉTAPE 10 : Matrice de confusion complète
# ─────────────────────────────────────────────
fig2, ax = plt.subplots(figsize=(6, 5))
cm_full = confusion_matrix(df['classe'], df['classe_predite'], labels=classes_order)
sns.heatmap(cm_full, annot=True, fmt='d', cmap='Blues', ax=ax,
            xticklabels=classes_order, yticklabels=classes_order,
            linewidths=0.5, linecolor='gray')
ax.set_xlabel('Classe prédite', fontsize=11)
ax.set_ylabel('Classe réelle', fontsize=11)
acc_full = accuracy_score(df['classe'], df['classe_predite'])
ax.set_title(f'Matrice de confusion — 22 régions complètes\nPrécision globale : {acc_full*100:.1f}%',
             fontweight='bold')
plt.tight_layout()
plt.savefig('matrice_confusion_lda.png', dpi=150, bbox_inches='tight')
plt.show()
print("   ✅ Matrice de confusion sauvegardée : matrice_confusion_lda.png")


# ─────────────────────────────────────────────
# RÉSUMÉ FINAL
# ─────────────────────────────────────────────
print("\n" + "=" * 65)
print("  ✅ PROJET LDA TERMINÉ AVEC SUCCÈS !")
print(f"  Précision sur données test     : {acc*100:.1f}%")
print(f"  Validation croisée (5-fold)    : {cv_scores.mean()*100:.1f}%")
print(f"  Variance expliquée LD1+LD2     : {(var1+var2):.1f}%")
print(f"  Régions bien classées (global) : {df['correct'].sum()}/22")
print("=" * 65)
print("\n  Classement final des 22 régions :")
for cls in ['Élevé', 'Moyen', 'Faible']:
    regions = df[df['classe']==cls]['region'].tolist()
    print(f"\n  🟢 Classe {cls} ({len(regions)} régions) :")
    for r in regions:
        print(f"     → {r}")
