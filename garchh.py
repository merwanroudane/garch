import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from scipy import stats
import warnings

warnings.filterwarnings('ignore')

# Configuration de la page
st.set_page_config(
    page_title="Hétéroscédasticité Conditionnelle",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS personnalisé
st.markdown("""
    <style>
    .main-title {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        font-weight: bold;
        margin-bottom: 2rem;
    }
    .section-title {
        font-size: 2rem;
        color: #2ca02c;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .concept-box {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
        margin: 10px 0;
    }
    .formula-box {
        background-color: #fff3cd;
        padding: 15px;
        border-radius: 5px;
        border: 2px solid #ffc107;
        margin: 10px 0;
    }
    .info-box {
        background-color: #d1ecf1;
        padding: 15px;
        border-radius: 5px;
        border-left: 5px solid #17a2b8;
        margin: 10px 0;
    }
    </style>
""", unsafe_allow_html=True)

# Titre principal
st.markdown('<p class="main-title">📊 Économétrie de la Finance</p>', unsafe_allow_html=True)
st.markdown('<h2 style="text-align: center; color: #ff7f0e;">Chapitre 03 : L\'Hétéroscédasticité Conditionnelle</h2>',
            unsafe_allow_html=True)
st.markdown('<p style="text-align: center; font-style: italic;">Application créée par Dr Hocine Belhimer</p>',
            unsafe_allow_html=True)

st.markdown("---")

# Sidebar pour la navigation
st.sidebar.title("📚 Navigation")
section = st.sidebar.radio(
    "Choisissez une section :",
    ["🏠 Introduction",
     "1️⃣ Modèles ARMA et leurs limites",
     "2️⃣ Modèles ARCH",
     "3️⃣ Modèles GARCH",
     "4️⃣ Extensions : TGARCH et EGARCH",
     "5️⃣ Extension : GARCH-M",
     "🎮 Simulation Interactive"]
)

# ============================================================================
# SECTION 0 : INTRODUCTION
# ============================================================================
if section == "🏠 Introduction":
    st.markdown('<p class="section-title">Introduction à l\'Hétéroscédasticité Conditionnelle</p>',
                unsafe_allow_html=True)

    col1, col2 = st.columns([2, 1])

    with col1:
        st.markdown("""
        <div class="concept-box">
        <h3>🎯 Qu'est-ce que l'hétéroscédasticité conditionnelle ?</h3>
        <p><strong>Définition simple :</strong> C'est quand la volatilité (variabilité) d'une série financière 
        change au fil du temps.</p>

        <p><strong>Exemple concret :</strong> Le prix des actions varie plus pendant les crises 
        (haute volatilité) et moins pendant les périodes calmes (basse volatilité).</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="info-box">
        <h4>📌 Pourquoi c'est important ?</h4>
        <ul>
            <li>✅ Mesurer le risque financier</li>
            <li>✅ Prévoir la volatilité future</li>
            <li>✅ Optimiser les portefeuilles d'investissement</li>
            <li>✅ Calculer la Value at Risk (VaR)</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.image("https://via.placeholder.com/300x400.png?text=Volatilité+Financière",
                 caption="Volatilité des marchés financiers")

    # Animation interactive : Comparaison homoscédasticité vs hétéroscédasticité
    st.markdown("### 🎬 Animation : Homoscédasticité vs Hétéroscédasticité")

    n_points = st.slider("Nombre de points", 50, 500, 200, key="intro_slider")

    # Génération des données
    t = np.linspace(0, 10, n_points)

    # Série homoscédastique (variance constante)
    homo_series = np.sin(t) + np.random.normal(0, 0.3, n_points)

    # Série hétéroscédastique (variance changeante)
    volatility = 0.1 + 0.5 * np.abs(np.sin(t))
    hetero_series = np.sin(t) + np.random.normal(0, 1, n_points) * volatility

    fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=("Série Homoscédastique (variance constante)",
                        "Série Hétéroscédastique (variance changeante)"),
        vertical_spacing=0.15
    )

    fig.add_trace(go.Scatter(x=t, y=homo_series, mode='lines', name='Homoscédastique',
                             line=dict(color='blue')), row=1, col=1)
    fig.add_trace(go.Scatter(x=t, y=hetero_series, mode='lines', name='Hétéroscédastique',
                             line=dict(color='red')), row=2, col=1)

    fig.update_layout(height=600, showlegend=True, title_text="Comparaison des séries")
    fig.update_xaxes(title_text="Temps", row=2, col=1)
    fig.update_yaxes(title_text="Valeur", row=1, col=1)
    fig.update_yaxes(title_text="Valeur", row=2, col=1)

    st.plotly_chart(fig, use_container_width=True)

# ============================================================================
# SECTION 1 : MODÈLES ARMA ET LEURS LIMITES
# ============================================================================
elif section == "1️⃣ Modèles ARMA et leurs limites":
    st.markdown('<p class="section-title">1️⃣ Les Modèles de la Famille ARMA et leurs Limites</p>',
                unsafe_allow_html=True)

    st.markdown("""
    <div class="concept-box">
    <h3>📖 Rappel : Les modèles ARMA</h3>
    <p><strong>ARMA</strong> = <strong>AR</strong>uto<strong>R</strong>egressive <strong>M</strong>oving <strong>A</strong>verage</p>
    <p>Ces modèles combinent :</p>
    <ul>
        <li><strong>AR (AutoRégressif)</strong> : La valeur actuelle dépend des valeurs passées</li>
        <li><strong>MA (Moyenne Mobile)</strong> : La valeur actuelle dépend des erreurs passées</li>
    </ul>
    </div>
    """, unsafe_allow_html=True)

    # Formules mathématiques
    st.markdown("### 📐 Formules Mathématiques")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="formula-box">', unsafe_allow_html=True)
        st.markdown("**Modèle AR(p) :**")
        st.latex(r"y_t = c + \phi_1 y_{t-1} + \phi_2 y_{t-2} + ... + \phi_p y_{t-p} + \varepsilon_t")
        st.markdown("Où :")
        st.latex(r"\varepsilon_t \sim N(0, \sigma^2)")
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="formula-box">', unsafe_allow_html=True)
        st.markdown("**Modèle MA(q) :**")
        st.latex(r"y_t = \mu + \varepsilon_t + \theta_1 \varepsilon_{t-1} + ... + \theta_q \varepsilon_{t-q}")
        st.markdown("Où :")
        st.latex(r"\varepsilon_t \sim N(0, \sigma^2)")
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="formula-box">', unsafe_allow_html=True)
    st.markdown("**Modèle ARMA(p,q) complet :**")
    st.latex(r"y_t = c + \sum_{i=1}^{p} \phi_i y_{t-i} + \varepsilon_t + \sum_{j=1}^{q} \theta_j \varepsilon_{t-j}")
    st.markdown('</div>', unsafe_allow_html=True)

    # Limites des modèles ARMA
    st.markdown("### ⚠️ Limites des Modèles ARMA pour la Finance")

    st.markdown("""
    <div class="info-box">
    <h4>Problème principal : Variance constante</h4>
    <p>Les modèles ARMA supposent que <strong>σ² est constant</strong> dans le temps.</p>
    <p>❌ Ceci est <strong>irréaliste</strong> pour les données financières !</p>

    <h4>Observations empiriques en finance :</h4>
    <ul>
        <li>📈 <strong>Clustering de volatilité</strong> : Les périodes de forte volatilité sont suivies de périodes de forte volatilité</li>
        <li>📊 <strong>Kurtosis élevé</strong> : Les rendements ont des queues épaisses (plus d'événements extrêmes)</li>
        <li>🔄 <strong>Asymétrie</strong> : Les chocs négatifs augmentent plus la volatilité que les chocs positifs</li>
    </ul>
    </div>
    """, unsafe_allow_html=True)

    # Simulation interactive
    st.markdown("### 🎮 Simulation : Visualisation du Clustering de Volatilité")

    col1, col2 = st.columns([1, 2])

    with col1:
        st.markdown("**Paramètres de simulation :**")
        n_obs = st.slider("Nombre d'observations", 100, 1000, 500, key="arma_n")
        play_speed = st.slider("Vitesse d'animation (ms)", 50, 500, 100, key="arma_speed")
        show_animation = st.checkbox("Afficher l'animation", value=True, key="arma_anim")

    # Génération de rendements avec clustering de volatilité
    np.random.seed(42)
    returns = np.zeros(n_obs)
    volatility = np.zeros(n_obs)
    volatility[0] = 1.0

    for t in range(1, n_obs):
        # Modèle simple de volatilité changeante
        volatility[t] = 0.05 + 0.9 * volatility[t - 1] + 0.1 * returns[t - 1] ** 2
        returns[t] = np.random.normal(0, 1) * np.sqrt(volatility[t])

    with col2:
        if show_animation:
            # Animation avec bouton play
            frames_to_show = st.slider("Nombre de points à afficher", 50, n_obs, n_obs, key="arma_frames")

            fig = go.Figure()

            # Rendements
            fig.add_trace(go.Scatter(
                x=list(range(frames_to_show)),
                y=returns[:frames_to_show],
                mode='lines',
                name='Rendements',
                line=dict(color='blue', width=1)
            ))

            # Zones de haute volatilité
            fig.add_trace(go.Scatter(
                x=list(range(frames_to_show)),
                y=2 * np.sqrt(volatility[:frames_to_show]),
                mode='lines',
                name='±2σ (volatilité)',
                line=dict(color='red', dash='dash'),
                opacity=0.5
            ))

            fig.add_trace(go.Scatter(
                x=list(range(frames_to_show)),
                y=-2 * np.sqrt(volatility[:frames_to_show]),
                mode='lines',
                name='',
                line=dict(color='red', dash='dash'),
                opacity=0.5,
                showlegend=False
            ))

            fig.update_layout(
                title="Clustering de Volatilité : Les périodes calmes et turbulentes",
                xaxis_title="Temps",
                yaxis_title="Rendements",
                height=500,
                hovermode='x unified'
            )

            st.plotly_chart(fig, use_container_width=True)

        st.markdown("""
        **💡 Observations :**
        - Les grandes variations (positives ou négatives) sont suivies de grandes variations
        - Les petites variations sont suivies de petites variations
        - C'est le **clustering de volatilité** !
        """)

# ============================================================================
# SECTION 2 : MODÈLES ARCH
# ============================================================================
elif section == "2️⃣ Modèles ARCH":
    st.markdown('<p class="section-title">2️⃣ Les Modèles ARCH</p>', unsafe_allow_html=True)

    st.markdown("""
    <div class="concept-box">
    <h3>🎯 Qu'est-ce qu'un modèle ARCH ?</h3>
    <p><strong>ARCH</strong> = <strong>A</strong>uto<strong>R</strong>egressive <strong>C</strong>onditional <strong>H</strong>eteroskedasticity</p>
    <p><strong>Idée principale :</strong> La variance n'est plus constante, elle dépend des erreurs passées !</p>

    <p>🏆 <em>Prix Nobel d'économie 2003 : Robert Engle pour le développement des modèles ARCH</em></p>
    </div>
    """, unsafe_allow_html=True)

    # Formule mathématique
    st.markdown("### 📐 Formulation Mathématique")

    col1, col2 = st.columns([3, 2])

    with col1:
        st.markdown('<div class="formula-box">', unsafe_allow_html=True)
        st.markdown("**Modèle ARCH(q) :**")
        st.markdown("**Équation de la moyenne :**")
        st.latex(r"y_t = \mu + \varepsilon_t")

        st.markdown("**Équation de la variance conditionnelle :**")
        st.latex(
            r"\sigma_t^2 = \alpha_0 + \alpha_1 \varepsilon_{t-1}^2 + \alpha_2 \varepsilon_{t-2}^2 + ... + \alpha_q \varepsilon_{t-q}^2")

        st.markdown("**Avec :**")
        st.latex(r"\varepsilon_t = \sigma_t \cdot z_t, \quad z_t \sim N(0,1)")

        st.markdown("**Contraintes :**")
        st.latex(r"\alpha_0 > 0, \quad \alpha_i \geq 0 \text{ pour } i=1,...,q")
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="info-box">
        <h4>📝 Interprétation :</h4>
        <ul>
            <li><strong>α₀</strong> : Volatilité de base</li>
            <li><strong>αᵢ</strong> : Impact des chocs passés</li>
            <li><strong>σₜ²</strong> : Variance conditionnelle (change dans le temps)</li>
            <li><strong>εₜ</strong> : Résidu</li>
            <li><strong>zₜ</strong> : Bruit blanc standard</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)

    # Exemple ARCH(1)
    st.markdown("### 🔍 Focus sur ARCH(1) - Le modèle le plus simple")

    st.markdown('<div class="formula-box">', unsafe_allow_html=True)
    st.markdown("**Modèle ARCH(1) :**")
    st.latex(r"\sigma_t^2 = \alpha_0 + \alpha_1 \varepsilon_{t-1}^2")
    st.markdown("""
    **Signification :** La variance d'aujourd'hui dépend du carré de l'erreur d'hier !
    - Si le choc d'hier était grand → La volatilité d'aujourd'hui sera grande
    - Si le choc d'hier était petit → La volatilité d'aujourd'hui sera petite
    """)
    st.markdown('</div>', unsafe_allow_html=True)

    # Simulation interactive ARCH(1)
    st.markdown("### 🎮 Simulation Interactive : Modèle ARCH(1)")

    col1, col2 = st.columns([1, 2])

    with col1:
        st.markdown("**Paramètres du modèle ARCH(1) :**")
        alpha0 = st.slider("α₀ (volatilité de base)", 0.01, 0.5, 0.1, 0.01, key="arch_alpha0")
        alpha1 = st.slider("α₁ (persistance)", 0.0, 0.95, 0.8, 0.05, key="arch_alpha1")
        n_obs_arch = st.slider("Nombre d'observations", 100, 1000, 500, key="arch_n")

        st.markdown(f"""
        <div class="info-box">
        <h4>Paramètres choisis :</h4>
        <ul>
            <li>α₀ = {alpha0} (variance de base)</li>
            <li>α₁ = {alpha1} (effet mémoire)</li>
        </ul>
        <p><strong>Variance inconditionnelle :</strong></p>
        """, unsafe_allow_html=True)

        if alpha1 < 1:
            var_uncon = alpha0 / (1 - alpha1)
            st.latex(
                f"Var(\\varepsilon_t) = \\frac{{\\alpha_0}}{{1-\\alpha_1}} = \\frac{{{alpha0}}}{{1-{alpha1}}} = {var_uncon:.4f}")
        else:
            st.warning("⚠️ α₁ doit être < 1 pour la stationnarité!")

        st.markdown('</div>', unsafe_allow_html=True)

    # Simulation
    np.random.seed(42)
    epsilon = np.zeros(n_obs_arch)
    sigma2 = np.zeros(n_obs_arch)
    sigma2[0] = alpha0 / (1 - alpha1) if alpha1 < 1 else alpha0

    for t in range(1, n_obs_arch):
        sigma2[t] = alpha0 + alpha1 * epsilon[t - 1] ** 2
        epsilon[t] = np.sqrt(sigma2[t]) * np.random.normal(0, 1)

    with col2:
        # Graphique avec 3 sous-graphiques
        fig = make_subplots(
            rows=3, cols=1,
            subplot_titles=("Rendements (εₜ)",
                            "Variance Conditionnelle (σₜ²)",
                            "Carrés des Rendements (εₜ²)"),
            vertical_spacing=0.1,
            row_heights=[0.33, 0.33, 0.33]
        )

        # Rendements
        fig.add_trace(go.Scatter(
            x=list(range(n_obs_arch)),
            y=epsilon,
            mode='lines',
            name='εₜ',
            line=dict(color='blue', width=1)
        ), row=1, col=1)

        # Variance conditionnelle
        fig.add_trace(go.Scatter(
            x=list(range(n_obs_arch)),
            y=sigma2,
            mode='lines',
            name='σₜ²',
            line=dict(color='red', width=2)
        ), row=2, col=1)

        # Carrés des rendements
        fig.add_trace(go.Scatter(
            x=list(range(n_obs_arch)),
            y=epsilon ** 2,
            mode='lines',
            name='εₜ²',
            line=dict(color='green', width=1)
        ), row=3, col=1)

        fig.update_layout(height=800, showlegend=True, title_text="Simulation ARCH(1)")
        fig.update_xaxes(title_text="Temps", row=3, col=1)

        st.plotly_chart(fig, use_container_width=True)

    st.markdown("""
    **💡 Observations importantes :**
    - 🔵 **Rendements** : Variance changeante visible à l'œil nu
    - 🔴 **Variance conditionnelle** : Varie dans le temps (hétéroscédasticité)
    - 🟢 **Carrés des rendements** : Montre le clustering de volatilité
    - ⚡ Quand α₁ est élevé, la volatilité persiste longtemps après un choc
    """)

    # Avantages et limites
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="concept-box">
        <h4>✅ Avantages du modèle ARCH :</h4>
        <ul>
            <li>✓ Capture la volatilité changeante</li>
            <li>✓ Modélise le clustering de volatilité</li>
            <li>✓ Simple à comprendre et à estimer</li>
            <li>✓ Fondation pour les modèles plus complexes</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="info-box">
        <h4>⚠️ Limites du modèle ARCH :</h4>
        <ul>
            <li>✗ Nécessite souvent un ordre q élevé</li>
            <li>✗ Beaucoup de paramètres à estimer</li>
            <li>✗ Pas d'effet de levier (asymétrie)</li>
            <li>✗ Réponse lente aux chocs</li>
        </ul>
        <p>➡️ <strong>Solution : Modèle GARCH !</strong></p>
        </div>
        """, unsafe_allow_html=True)

# ============================================================================
# SECTION 3 : MODÈLES GARCH
# ============================================================================
elif section == "3️⃣ Modèles GARCH":
    st.markdown('<p class="section-title">3️⃣ Les Modèles GARCH</p>', unsafe_allow_html=True)

    st.markdown("""
    <div class="concept-box">
    <h3>🎯 Qu'est-ce qu'un modèle GARCH ?</h3>
    <p><strong>GARCH</strong> = <strong>G</strong>eneralized <strong>ARCH</strong></p>
    <p><strong>Amélioration majeure :</strong> En plus des erreurs passées, la variance dépend aussi de ses propres valeurs passées !</p>

    <p>💡 <em>C'est comme un modèle ARMA, mais pour la variance !</em></p>
    </div>
    """, unsafe_allow_html=True)

    # Formule mathématique
    st.markdown("### 📐 Formulation Mathématique")

    st.markdown('<div class="formula-box">', unsafe_allow_html=True)
    st.markdown("**Modèle GARCH(p,q) :**")

    col1, col2 = st.columns([3, 2])

    with col1:
        st.markdown("**Équation de la moyenne :**")
        st.latex(r"y_t = \mu + \varepsilon_t")

        st.markdown("**Équation de la variance conditionnelle :**")
        st.latex(
            r"\sigma_t^2 = \omega + \sum_{i=1}^{q} \alpha_i \varepsilon_{t-i}^2 + \sum_{j=1}^{p} \beta_j \sigma_{t-j}^2")

        st.markdown("**Forme compacte (notation opérateur) :**")
        st.latex(r"\sigma_t^2 = \omega + \alpha(L)\varepsilon_t^2 + \beta(L)\sigma_t^2")

        st.markdown("**Avec :**")
        st.latex(r"\varepsilon_t = \sigma_t \cdot z_t, \quad z_t \sim N(0,1)")

        st.markdown("**Contraintes :**")
        st.latex(r"\omega > 0, \quad \alpha_i \geq 0, \quad \beta_j \geq 0")
        st.latex(r"\sum_{i=1}^{q}\alpha_i + \sum_{j=1}^{p}\beta_j < 1 \quad \text{(stationnarité)}")

    with col2:
        st.markdown("""
        <div class="info-box">
        <h4>📝 Composants :</h4>
        <ul>
            <li><strong>ω</strong> : Constante (volatilité de base)</li>
            <li><strong>αᵢ</strong> : Coefficients ARCH (chocs passés)</li>
            <li><strong>βⱼ</strong> : Coefficients GARCH (variance passée)</li>
            <li><strong>p</strong> : Ordre GARCH</li>
            <li><strong>q</strong> : Ordre ARCH</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

    # Focus GARCH(1,1)
    st.markdown("### 🔍 Le Modèle GARCH(1,1) - Le Plus Utilisé en Finance")

    st.markdown('<div class="formula-box">', unsafe_allow_html=True)
    st.markdown("**GARCH(1,1) :**")
    st.latex(r"\sigma_t^2 = \omega + \alpha \varepsilon_{t-1}^2 + \beta \sigma_{t-1}^2")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        **Terme ARCH (α)**
        - Capture les **chocs récents**
        - Réaction immédiate
        - Impact de court terme
        """)

    with col2:
        st.markdown("""
        **Terme GARCH (β)**
        - Capture la **persistance**
        - Effet de mémoire
        - Impact de long terme
        """)

    with col3:
        st.markdown("""
        **Persistance totale**
        - **α + β** mesure la persistance
        - Si α+β proche de 1 : forte persistance
        - Si α+β < 1 : stationnarité
        """)

    st.markdown('</div>', unsafe_allow_html=True)

    # Variance inconditionnelle
    st.markdown("### 📊 Variance Inconditionnelle")

    st.markdown('<div class="formula-box">', unsafe_allow_html=True)
    st.markdown("Si le processus est stationnaire (α + β < 1), la variance inconditionnelle existe :")
    st.latex(r"Var(\varepsilon_t) = \frac{\omega}{1 - \alpha - \beta}")
    st.markdown('</div>', unsafe_allow_html=True)

    # Simulation interactive GARCH(1,1)
    st.markdown("### 🎮 Simulation Interactive : Modèle GARCH(1,1)")

    col1, col2 = st.columns([1, 2])

    with col1:
        st.markdown("**Paramètres du modèle :**")
        omega = st.slider("ω (constante)", 0.001, 0.1, 0.01, 0.001, key="garch_omega")
        alpha = st.slider("α (effet ARCH)", 0.0, 0.3, 0.1, 0.01, key="garch_alpha")
        beta = st.slider("β (effet GARCH)", 0.0, 0.95, 0.85, 0.01, key="garch_beta")
        n_obs_garch = st.slider("Nombre d'observations", 100, 2000, 1000, key="garch_n")

        persistence = alpha + beta

        st.markdown(f"""
        <div class="info-box">
        <h4>📈 Analyse des paramètres :</h4>
        <ul>
            <li>ω = {omega}</li>
            <li>α = {alpha}</li>
            <li>β = {beta}</li>
            <li><strong>Persistance (α+β) = {persistence:.4f}</strong></li>
        </ul>
        """, unsafe_allow_html=True)

        if persistence < 1:
            var_uncon = omega / (1 - persistence)
            st.markdown(f"""
            <p><strong>✅ Processus stationnaire !</strong></p>
            <p>Variance inconditionnelle = {var_uncon:.6f}</p>
            <p>Volatilité inconditionnelle = {np.sqrt(var_uncon):.4f}</p>
            """, unsafe_allow_html=True)

            # Demi-vie du choc
            if persistence > 0:
                half_life = np.log(0.5) / np.log(persistence)
                st.markdown(f"<p><strong>Demi-vie du choc :</strong> {half_life:.2f} périodes</p>",
                            unsafe_allow_html=True)
        else:
            st.markdown("""
            <p><strong>⚠️ Processus non-stationnaire !</strong></p>
            <p>α + β ≥ 1 : Variance explosive</p>
            """, unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)

        # Choix du type de graphique
        plot_type = st.radio("Type de visualisation :",
                             ["Standard", "Avec animation progressive"],
                             key="garch_plot_type")

    # Simulation GARCH(1,1)
    np.random.seed(42)
    epsilon_garch = np.zeros(n_obs_garch)
    sigma2_garch = np.zeros(n_obs_garch)

    # Initialisation
    if persistence < 1:
        sigma2_garch[0] = omega / (1 - persistence)
    else:
        sigma2_garch[0] = omega

    for t in range(1, n_obs_garch):
        sigma2_garch[t] = omega + alpha * epsilon_garch[t - 1] ** 2 + beta * sigma2_garch[t - 1]
        epsilon_garch[t] = np.sqrt(sigma2_garch[t]) * np.random.normal(0, 1)

    sigma_garch = np.sqrt(sigma2_garch)

    with col2:
        if plot_type == "Standard":
            # Graphique complet
            fig = make_subplots(
                rows=4, cols=1,
                subplot_titles=("Rendements (εₜ)",
                                "Volatilité Conditionnelle (σₜ)",
                                "Variance Conditionnelle (σₜ²)",
                                "Rendements Standardisés (εₜ/σₜ)"),
                vertical_spacing=0.08,
                row_heights=[0.25, 0.25, 0.25, 0.25]
            )

            # Rendements
            fig.add_trace(go.Scatter(
                x=list(range(n_obs_garch)),
                y=epsilon_garch,
                mode='lines',
                name='Rendements',
                line=dict(color='blue', width=1)
            ), row=1, col=1)

            # Volatilité
            fig.add_trace(go.Scatter(
                x=list(range(n_obs_garch)),
                y=sigma_garch,
                mode='lines',
                name='Volatilité',
                line=dict(color='red', width=1.5)
            ), row=2, col=1)

            # Variance
            fig.add_trace(go.Scatter(
                x=list(range(n_obs_garch)),
                y=sigma2_garch,
                mode='lines',
                name='Variance',
                line=dict(color='green', width=1.5)
            ), row=3, col=1)

            # Rendements standardisés
            std_residuals = epsilon_garch / sigma_garch
            fig.add_trace(go.Scatter(
                x=list(range(n_obs_garch)),
                y=std_residuals,
                mode='lines',
                name='Résidus std.',
                line=dict(color='purple', width=1)
            ), row=4, col=1)

            # Lignes horizontales pour les résidus standardisés
            fig.add_hline(y=2, line_dash="dash", line_color="red", opacity=0.5, row=4, col=1)
            fig.add_hline(y=-2, line_dash="dash", line_color="red", opacity=0.5, row=4, col=1)

            fig.update_layout(height=1000, showlegend=True, title_text="Simulation GARCH(1,1)")
            fig.update_xaxes(title_text="Temps", row=4, col=1)

            st.plotly_chart(fig, use_container_width=True)

        else:  # Animation progressive
            frames_garch = st.slider("Observations à afficher", 50, n_obs_garch, n_obs_garch, key="garch_frames")

            fig = go.Figure()

            # Rendements
            fig.add_trace(go.Scatter(
                x=list(range(frames_garch)),
                y=epsilon_garch[:frames_garch],
                mode='lines',
                name='Rendements',
                line=dict(color='lightblue', width=1)
            ))

            # Enveloppe de volatilité
            fig.add_trace(go.Scatter(
                x=list(range(frames_garch)),
                y=2 * sigma_garch[:frames_garch],
                mode='lines',
                name='+2σₜ',
                line=dict(color='red', dash='dash'),
                opacity=0.6
            ))

            fig.add_trace(go.Scatter(
                x=list(range(frames_garch)),
                y=-2 * sigma_garch[:frames_garch],
                mode='lines',
                name='-2σₜ',
                line=dict(color='red', dash='dash'),
                opacity=0.6,
                fill='tonexty',
                fillcolor='rgba(255,0,0,0.1)'
            ))

            fig.update_layout(
                title="Rendements avec enveloppe de volatilité ±2σₜ",
                xaxis_title="Temps",
                yaxis_title="Valeur",
                height=500,
                hovermode='x unified'
            )

            st.plotly_chart(fig, use_container_width=True)

    # Statistiques descriptives
    st.markdown("### 📊 Statistiques de la Simulation")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Moyenne des rendements", f"{np.mean(epsilon_garch):.6f}")
        st.metric("Écart-type des rendements", f"{np.std(epsilon_garch):.4f}")

    with col2:
        st.metric("Moyenne de σₜ", f"{np.mean(sigma_garch):.4f}")
        st.metric("Max de σₜ", f"{np.max(sigma_garch):.4f}")

    with col3:
        skewness = pd.Series(epsilon_garch).skew()
        kurtosis = pd.Series(epsilon_garch).kurtosis()
        st.metric("Asymétrie (Skewness)", f"{skewness:.3f}")
        st.metric("Kurtosis", f"{kurtosis:.3f}")

    with col4:
        std_resid = epsilon_garch / sigma_garch
        st.metric("Moy. résidus std.", f"{np.mean(std_resid):.4f}")
        st.metric("Std résidus std.", f"{np.std(std_resid):.4f}")

    # Interprétation
    st.markdown("""
    **💡 Interprétation :**
    - Les résidus standardisés devraient être ~ N(0,1)
    - Le kurtosis > 3 indique des queues épaisses (typique en finance)
    - La volatilité varie dans le temps selon les chocs passés
    """)

    # Comparaison ARCH vs GARCH
    st.markdown("### ⚖️ ARCH vs GARCH : Comparaison")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="concept-box">
        <h4>ARCH(q)</h4>
        <p><strong>Formule :</strong></p>
        """, unsafe_allow_html=True)
        st.latex(r"\sigma_t^2 = \omega + \sum_{i=1}^{q} \alpha_i \varepsilon_{t-i}^2")
        st.markdown("""
        <p><strong>Caractéristiques :</strong></p>
        <ul>
            <li>✓ Simple conceptuellement</li>
            <li>✗ Nécessite souvent q élevé</li>
            <li>✗ Beaucoup de paramètres</li>
            <li>✗ Réaction lente</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="concept-box">
        <h4>GARCH(p,q)</h4>
        <p><strong>Formule :</strong></p>
        """, unsafe_allow_html=True)
        st.latex(
            r"\sigma_t^2 = \omega + \sum_{i=1}^{q} \alpha_i \varepsilon_{t-i}^2 + \sum_{j=1}^{p} \beta_j \sigma_{t-j}^2")
        st.markdown("""
        <p><strong>Caractéristiques :</strong></p>
        <ul>
            <li>✓ Parcimonieux (peu de paramètres)</li>
            <li>✓ Capture bien la persistance</li>
            <li>✓ GARCH(1,1) souvent suffisant</li>
            <li>✓ Meilleure prévision</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)

# ============================================================================
# SECTION 4 : EXTENSIONS TGARCH ET EGARCH
# ============================================================================
elif section == "4️⃣ Extensions : TGARCH et EGARCH":
    st.markdown('<p class="section-title">4️⃣ Extensions : TGARCH et EGARCH</p>', unsafe_allow_html=True)

    st.markdown("""
    <div class="concept-box">
    <h3>🎯 Pourquoi ces extensions ?</h3>
    <p><strong>Observation empirique :</strong> En finance, les <strong>mauvaises nouvelles</strong> (chocs négatifs) 
    augmentent plus la volatilité que les bonnes nouvelles (chocs positifs) de même amplitude.</p>

    <p>📉 C'est <strong>l'effet de levier</strong> (Leverage Effect)</p>
    <p>❌ Le GARCH standard ne capture pas cette <strong>asymétrie</strong> !</p>
    </div>
    """, unsafe_allow_html=True)

    # Illustration de l'effet de levier
    st.markdown("### 📊 Illustration de l'Effet de Levier")

    col1, col2 = st.columns([1, 2])

    with col1:
        st.markdown("""
        <div class="info-box">
        <h4>💡 Exemple concret :</h4>
        <p>Un choc de <strong>-5%</strong> augmente la volatilité <strong>plus</strong> 
        qu'un choc de <strong>+5%</strong></p>

        <p><strong>Pourquoi ?</strong></p>
        <ul>
            <li>📉 Baisse → Panique → Plus de volatilité</li>
            <li>📈 Hausse → Confiance → Moins de volatilité</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        # Graphique illustratif
        shocks = np.linspace(-3, 3, 100)
        symmetric = shocks ** 2
        asymmetric = shocks ** 2 + 0.5 * shocks * (shocks < 0)

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=shocks, y=symmetric, mode='lines',
                                 name='GARCH (symétrique)', line=dict(color='blue', width=2)))
        fig.add_trace(go.Scatter(x=shocks, y=asymmetric, mode='lines',
                                 name='TGARCH/EGARCH (asymétrique)', line=dict(color='red', width=2, dash='dash')))

        fig.update_layout(
            title="Impact du choc sur la variance",
            xaxis_title="Choc (εₜ)",
            yaxis_title="Contribution à la variance",
            height=400,
            hovermode='x unified'
        )

        st.plotly_chart(fig, use_container_width=True)

    # TGARCH
    st.markdown("### 📐 1. Modèle TGARCH (Threshold GARCH)")

    st.markdown("""
    <div class="concept-box">
    <h4>🎯 Idée du TGARCH :</h4>
    <p>Ajouter un terme qui distingue l'impact des chocs positifs et négatifs</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="formula-box">', unsafe_allow_html=True)
    st.markdown("**TGARCH(1,1) - Formule :**")
    st.latex(
        r"\sigma_t^2 = \omega + \alpha \varepsilon_{t-1}^2 + \gamma \varepsilon_{t-1}^2 I_{t-1} + \beta \sigma_{t-1}^2")

    st.markdown("**Où :**")
    st.latex(
        r"I_{t-1} = \begin{cases} 1 & \text{si } \varepsilon_{t-1} < 0 \text{ (choc négatif)} \\ 0 & \text{si } \varepsilon_{t-1} \geq 0 \text{ (choc positif)} \end{cases}")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        **Impact d'un choc POSITIF :**
        """)
        st.latex(r"\sigma_t^2 = \omega + \alpha \varepsilon_{t-1}^2 + \beta \sigma_{t-1}^2")

    with col2:
        st.markdown("""
        **Impact d'un choc NÉGATIF :**
        """)
        st.latex(r"\sigma_t^2 = \omega + (\alpha + \gamma) \varepsilon_{t-1}^2 + \beta \sigma_{t-1}^2")

    st.markdown("""
    **Interprétation du coefficient γ :**
    - Si **γ > 0** : Les chocs négatifs augmentent plus la volatilité (effet de levier)
    - Si **γ = 0** : Retour au GARCH standard (symétrie)
    - Si **γ < 0** : Les chocs positifs augmentent plus la volatilité (rare en finance)
    """)
    st.markdown('</div>', unsafe_allow_html=True)

    # Simulation TGARCH
    st.markdown("### 🎮 Simulation Interactive : TGARCH(1,1)")

    col1, col2 = st.columns([1, 2])

    with col1:
        st.markdown("**Paramètres du TGARCH(1,1) :**")
        omega_tg = st.slider("ω (constante)", 0.001, 0.1, 0.01, 0.001, key="tg_omega")
        alpha_tg = st.slider("α (effet symétrique)", 0.0, 0.3, 0.05, 0.01, key="tg_alpha")
        gamma_tg = st.slider("γ (effet asymétrique)", 0.0, 0.3, 0.15, 0.01, key="tg_gamma")
        beta_tg = st.slider("β (persistance)", 0.0, 0.95, 0.85, 0.01, key="tg_beta")
        n_obs_tg = st.slider("Nombre d'observations", 100, 2000, 1000, key="tg_n")

        st.markdown(f"""
        <div class="info-box">
        <h4>📊 Analyse :</h4>
        <ul>
            <li>Impact choc positif : α = {alpha_tg}</li>
            <li>Impact choc négatif : α+γ = {alpha_tg + gamma_tg}</li>
            <li>Différence : {gamma_tg}</li>
        </ul>
        <p><strong>{"✅ Effet de levier présent" if gamma_tg > 0 else "⚠️ Pas d'effet de levier"}</strong></p>
        </div>
        """, unsafe_allow_html=True)

    # Simulation
    np.random.seed(42)
    eps_tg = np.zeros(n_obs_tg)
    sig2_tg = np.zeros(n_obs_tg)
    sig2_tg[0] = omega_tg / (1 - alpha_tg - 0.5 * gamma_tg - beta_tg) if (
                                                                                     alpha_tg + 0.5 * gamma_tg + beta_tg) < 1 else omega_tg

    for t in range(1, n_obs_tg):
        indicator = 1 if eps_tg[t - 1] < 0 else 0
        sig2_tg[t] = omega_tg + alpha_tg * eps_tg[t - 1] ** 2 + gamma_tg * eps_tg[t - 1] ** 2 * indicator + beta_tg * \
                     sig2_tg[t - 1]
        eps_tg[t] = np.sqrt(sig2_tg[t]) * np.random.normal(0, 1)

    sig_tg = np.sqrt(sig2_tg)

    with col2:
        # Graphique
        fig = make_subplots(
            rows=3, cols=1,
            subplot_titles=("Rendements", "Volatilité Conditionnelle", "Asymétrie de la réponse"),
            vertical_spacing=0.1
        )

        # Rendements avec couleur selon le signe
        colors = ['red' if e < 0 else 'green' for e in eps_tg]
        fig.add_trace(go.Scatter(
            x=list(range(n_obs_tg)),
            y=eps_tg,
            mode='lines',
            name='Rendements',
            line=dict(color='blue', width=1)
        ), row=1, col=1)

        # Volatilité
        fig.add_trace(go.Scatter(
            x=list(range(n_obs_tg)),
            y=sig_tg,
            mode='lines',
            name='Volatilité',
            line=dict(color='red', width=1.5)
        ), row=2, col=1)

        # News impact curve
        shock_range = np.linspace(-4, 4, 200)
        impact_pos = alpha_tg * shock_range ** 2
        impact_neg = (alpha_tg + gamma_tg) * shock_range ** 2
        impact_curve = np.where(shock_range < 0, impact_neg, impact_pos)

        fig.add_trace(go.Scatter(
            x=shock_range,
            y=impact_curve,
            mode='lines',
            name='News Impact Curve',
            line=dict(color='purple', width=2)
        ), row=3, col=1)

        fig.update_layout(height=900, showlegend=True, title_text="Simulation TGARCH(1,1)")
        fig.update_xaxes(title_text="Choc εₜ₋₁", row=3, col=1)
        fig.update_yaxes(title_text="Contribution à σₜ²", row=3, col=1)

        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # EGARCH
    st.markdown("### 📐 2. Modèle EGARCH (Exponential GARCH)")

    st.markdown("""
    <div class="concept-box">
    <h4>🎯 Idée de l'EGARCH :</h4>
    <p>Modéliser le <strong>logarithme</strong> de la variance pour garantir σₜ² > 0 automatiquement</p>
    <p>Avantage : Pas besoin de contraintes sur les paramètres !</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="formula-box">', unsafe_allow_html=True)
    st.markdown("**EGARCH(1,1) - Formule :**")
    st.latex(
        r"\ln(\sigma_t^2) = \omega + \beta \ln(\sigma_{t-1}^2) + \alpha \left|\frac{\varepsilon_{t-1}}{\sigma_{t-1}}\right| + \gamma \frac{\varepsilon_{t-1}}{\sigma_{t-1}}")

    st.markdown("**Forme alternative plus claire :**")
    st.latex(r"\ln(\sigma_t^2) = \omega + \beta \ln(\sigma_{t-1}^2) + \alpha |z_{t-1}| + \gamma z_{t-1}")

    st.markdown("**Où :**")
    st.latex(r"z_{t-1} = \frac{\varepsilon_{t-1}}{\sigma_{t-1}} \text{ est le choc standardisé}")

    st.markdown("""
    **Interprétation des paramètres :**
    - **α** : Effet de la magnitude du choc (toujours positif via |z|)
    - **γ** : Effet du signe du choc (asymétrie)
      - Si **γ < 0** : Chocs négatifs augmentent plus la volatilité (effet de levier typique)
      - Si **γ = 0** : Modèle symétrique
    - **β** : Persistance (effet de la variance passée)

    **Impact total d'un choc standardisé z :**
    - Choc positif (z > 0) : α·z + γ·z = (α+γ)·z
    - Choc négatif (z < 0) : α·|z| + γ·z = α·|z| - γ·|z| = (α-γ)·|z|
    """)
    st.markdown('</div>', unsafe_allow_html=True)

    # Simulation EGARCH
    st.markdown("### 🎮 Simulation Interactive : EGARCH(1,1)")

    col1, col2 = st.columns([1, 2])

    with col1:
        st.markdown("**Paramètres de l'EGARCH(1,1) :**")
        omega_eg = st.slider("ω (constante)", -1.0, 0.0, -0.5, 0.05, key="eg_omega")
        alpha_eg = st.slider("α (effet magnitude)", 0.0, 0.5, 0.2, 0.01, key="eg_alpha")
        gamma_eg = st.slider("γ (effet signe)", -0.5, 0.5, -0.15, 0.01, key="eg_gamma")
        beta_eg = st.slider("β (persistance)", 0.0, 0.99, 0.95, 0.01, key="eg_beta")
        n_obs_eg = st.slider("Nombre d'observations", 100, 2000, 1000, key="eg_n")

        st.markdown(f"""
        <div class="info-box">
        <h4>📊 Analyse :</h4>
        <ul>
            <li>Impact choc positif unitaire : {alpha_eg + gamma_eg:.3f}</li>
            <li>Impact choc négatif unitaire : {alpha_eg - gamma_eg:.3f}</li>
            <li>Différence : {-2 * gamma_eg:.3f}</li>
        </ul>
        <p><strong>{"✅ Effet de levier (γ < 0)" if gamma_eg < 0 else "⚠️ Pas d'effet de levier standard"}</strong></p>
        </div>
        """, unsafe_allow_html=True)

    # Simulation EGARCH
    np.random.seed(42)
    eps_eg = np.zeros(n_obs_eg)
    ln_sig2_eg = np.zeros(n_obs_eg)
    ln_sig2_eg[0] = omega_eg / (1 - beta_eg)

    for t in range(1, n_obs_eg):
        z_prev = eps_eg[t - 1] / np.exp(0.5 * ln_sig2_eg[t - 1]) if ln_sig2_eg[t - 1] > -10 else eps_eg[t - 1]
        ln_sig2_eg[t] = omega_eg + beta_eg * ln_sig2_eg[t - 1] + alpha_eg * np.abs(z_prev) + gamma_eg * z_prev
        sig2_eg_t = np.exp(ln_sig2_eg[t])
        eps_eg[t] = np.sqrt(sig2_eg_t) * np.random.normal(0, 1)

    sig2_eg = np.exp(ln_sig2_eg)
    sig_eg = np.sqrt(sig2_eg)

    with col2:
        # Graphique
        fig = make_subplots(
            rows=4, cols=1,
            subplot_titles=("Rendements", "Volatilité", "Log-Variance", "News Impact Curve"),
            vertical_spacing=0.08,
            row_heights=[0.25, 0.25, 0.25, 0.25]
        )

        # Rendements
        fig.add_trace(go.Scatter(
            x=list(range(n_obs_eg)),
            y=eps_eg,
            mode='lines',
            name='Rendements',
            line=dict(color='blue', width=1)
        ), row=1, col=1)

        # Volatilité
        fig.add_trace(go.Scatter(
            x=list(range(n_obs_eg)),
            y=sig_eg,
            mode='lines',
            name='Volatilité',
            line=dict(color='red', width=1.5)
        ), row=2, col=1)

        # Log-variance
        fig.add_trace(go.Scatter(
            x=list(range(n_obs_eg)),
            y=ln_sig2_eg,
            mode='lines',
            name='ln(σₜ²)',
            line=dict(color='green', width=1.5)
        ), row=3, col=1)

        # News impact curve pour EGARCH
        z_range = np.linspace(-4, 4, 200)
        egarch_impact = alpha_eg * np.abs(z_range) + gamma_eg * z_range

        fig.add_trace(go.Scatter(
            x=z_range,
            y=egarch_impact,
            mode='lines',
            name='Impact sur ln(σₜ²)',
            line=dict(color='purple', width=2)
        ), row=4, col=1)

        fig.update_layout(height=1000, showlegend=True, title_text="Simulation EGARCH(1,1)")
        fig.update_xaxes(title_text="Choc standardisé z", row=4, col=1)
        fig.update_yaxes(title_text="Contribution à ln(σₜ²)", row=4, col=1)

        st.plotly_chart(fig, use_container_width=True)

    # Comparaison des News Impact Curves
    st.markdown("### 📊 Comparaison : GARCH vs TGARCH vs EGARCH")

    z_vals = np.linspace(-3, 3, 200)

    # GARCH symétrique
    garch_impact = 0.1 * z_vals ** 2

    # TGARCH
    tgarch_impact = np.where(z_vals < 0, (0.1 + 0.15) * z_vals ** 2, 0.1 * z_vals ** 2)

    # EGARCH (contribution à ln(sigma2))
    egarch_impact_vals = alpha_eg * np.abs(z_vals) + gamma_eg * z_vals

    fig = go.Figure()

    fig.add_trace(go.Scatter(x=z_vals, y=garch_impact, mode='lines',
                             name='GARCH (symétrique)', line=dict(color='blue', width=2)))
    fig.add_trace(go.Scatter(x=z_vals, y=tgarch_impact, mode='lines',
                             name='TGARCH (asymétrique)', line=dict(color='red', width=2)))
    fig.add_trace(go.Scatter(x=z_vals, y=egarch_impact_vals, mode='lines',
                             name='EGARCH (asymétrique)', line=dict(color='green', width=2)))

    fig.update_layout(
        title="Courbes d'impact des nouvelles (News Impact Curves)",
        xaxis_title="Choc standardisé (z)",
        yaxis_title="Impact sur la variance (ou log-variance)",
        height=500,
        hovermode='x unified'
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("""
    **💡 Observations :**
    - 🔵 **GARCH** : Courbe symétrique (parabole)
    - 🔴 **TGARCH** : Asymétrie visible (impact plus fort à gauche)
    - 🟢 **EGARCH** : Forme linéaire par morceaux, forte asymétrie
    """)

    # Tableau récapitulatif
    st.markdown("### 📋 Tableau Récapitulatif")

    comparison_df = pd.DataFrame({
        'Caractéristique': ['Formule', 'Asymétrie', 'Contraintes', 'σₜ² > 0', 'Interprétation'],
        'GARCH': ['σₜ² = ω + αεₜ₋₁² + βσₜ₋₁²', '❌ Non', '✓ Oui (α,β≥0)', '✓ Si contraintes', '⭐⭐⭐'],
        'TGARCH': ['σₜ² = ω + αεₜ₋₁² + γεₜ₋₁²I + βσₜ₋₁²', '✅ Oui (via γ)', '✓ Oui', '✓ Si contraintes', '⭐⭐⭐⭐'],
        'EGARCH': ['ln(σₜ²) = ω + β·ln(σₜ₋₁²) + α|z| + γz', '✅ Oui (via γ)', '❌ Non', '✅ Toujours', '⭐⭐⭐⭐⭐']
    })

    st.dataframe(comparison_df, use_container_width=True, hide_index=True)

# ============================================================================
# SECTION 5 : GARCH-M
# ============================================================================
elif section == "5️⃣ Extension : GARCH-M":
    st.markdown('<p class="section-title">5️⃣ Extension : GARCH-M (GARCH-in-Mean)</p>', unsafe_allow_html=True)

    st.markdown("""
    <div class="concept-box">
    <h3>🎯 L'idée du GARCH-M</h3>
    <p><strong>Principe fondamental en finance :</strong></p>
    <p>📈 <em>"Risque plus élevé ⟹ Rendement espéré plus élevé"</em></p>

    <p>Le modèle GARCH-M incorpore la <strong>prime de risque</strong> directement dans l'équation de rendement !</p>
    </div>
    """, unsafe_allow_html=True)

    # Motivation
    st.markdown("### 💡 Motivation")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="info-box">
        <h4>📊 Relation Risque-Rendement</h4>
        <p>En finance, on observe que :</p>
        <ul>
            <li>Périodes de <strong>haute volatilité</strong> → Rendements moyens plus élevés</li>
            <li>Périodes de <strong>basse volatilité</strong> → Rendements moyens plus faibles</li>
        </ul>
        <p><strong>Les investisseurs exigent une compensation pour le risque !</strong></p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="concept-box">
        <h4>🤔 Question clé :</h4>
        <p>Comment les investisseurs sont-ils rémunérés pour porter le risque ?</p>
        <p><strong>Réponse :</strong> Via une <strong>prime de risque</strong> qui dépend de la volatilité !</p>
        </div>
        """, unsafe_allow_html=True)

    # Formulation mathématique
    st.markdown("### 📐 Formulation Mathématique")

    st.markdown('<div class="formula-box">', unsafe_allow_html=True)
    st.markdown("**Modèle GARCH(1,1)-M complet :**")

    st.markdown("**Équation de la moyenne (avec prime de risque) :**")
    st.latex(r"y_t = \mu + \lambda \sigma_t^2 + \varepsilon_t")

    st.markdown("**ou alternative :**")
    st.latex(r"y_t = \mu + \lambda \sigma_t + \varepsilon_t")

    st.markdown("**Équation de la variance conditionnelle :**")
    st.latex(r"\sigma_t^2 = \omega + \alpha \varepsilon_{t-1}^2 + \beta \sigma_{t-1}^2")

    st.markdown("**Avec :**")
    st.latex(r"\varepsilon_t = \sigma_t \cdot z_t, \quad z_t \sim N(0,1)")

    st.markdown('</div>', unsafe_allow_html=True)

    # Interprétation des paramètres
    st.markdown("### 📝 Interprétation des Paramètres")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="concept-box">
        <h4>μ (mu)</h4>
        <p><strong>Rendement de base</strong></p>
        <p>Rendement moyen hors prime de risque</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="concept-box">
        <h4>λ (lambda)</h4>
        <p><strong>Prix du risque</strong></p>
        <p>Si λ > 0 : Prime de risque positive</p>
        <p>Si λ < 0 : Aversion au risque négative (rare)</p>
        <p>Si λ = 0 : Retour au GARCH standard</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="concept-box">
        <h4>σₜ² ou σₜ</h4>
        <p><strong>Mesure du risque</strong></p>
        <p>Peut être la variance ou l'écart-type selon la spécification</p>
        </div>
        """, unsafe_allow_html=True)

    # Exemple de calcul
    st.markdown("### 🧮 Exemple Numérique")

    st.markdown("""
    <div class="info-box">
    <p>Supposons λ = 0.5 et σₜ² = 0.04</p>
    <p><strong>Prime de risque :</strong></p>
    """, unsafe_allow_html=True)
    st.latex(r"\text{Prime de risque} = \lambda \times \sigma_t^2 = 0.5 \times 0.04 = 0.02 = 2\%")
    st.markdown("""
    <p>Le rendement espéré augmente de <strong>2%</strong> en raison du risque élevé !</p>
    </div>
    """, unsafe_allow_html=True)

    # Simulation interactive GARCH-M
    st.markdown("### 🎮 Simulation Interactive : GARCH(1,1)-M")

    col1, col2 = st.columns([1, 2])

    with col1:
        st.markdown("**Paramètres du modèle :**")

        st.markdown("*Équation de moyenne :*")
        mu_gm = st.slider("μ (rendement de base %)", -1.0, 5.0, 0.5, 0.1, key="gm_mu") / 100
        lambda_gm = st.slider("λ (prix du risque)", -5.0, 10.0, 3.0, 0.5, key="gm_lambda")
        risk_measure = st.radio("Mesure du risque dans la moyenne:",
                                ["Variance (σₜ²)", "Écart-type (σₜ)"], key="gm_risk")

        st.markdown("*Équation de variance :*")
        omega_gm = st.slider("ω", 0.001, 0.05, 0.01, 0.001, key="gm_omega")
        alpha_gm = st.slider("α", 0.0, 0.3, 0.1, 0.01, key="gm_alpha")
        beta_gm = st.slider("β", 0.0, 0.95, 0.85, 0.01, key="gm_beta")

        n_obs_gm = st.slider("Observations", 500, 3000, 1500, key="gm_n")

        st.markdown(f"""
        <div class="info-box">
        <h4>📊 Configuration :</h4>
        <ul>
            <li>Rendement de base : {mu_gm * 100:.2f}%</li>
            <li>Prix du risque λ : {lambda_gm}</li>
            <li>{"✅ Prime de risque positive" if lambda_gm > 0 else "⚠️ Prime de risque négative"}</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)

    # Simulation GARCH-M
    np.random.seed(42)
    y_gm = np.zeros(n_obs_gm)
    eps_gm = np.zeros(n_obs_gm)
    sig2_gm = np.zeros(n_obs_gm)

    # Initialisation
    if (alpha_gm + beta_gm) < 1:
        sig2_gm[0] = omega_gm / (1 - alpha_gm - beta_gm)
    else:
        sig2_gm[0] = omega_gm

    for t in range(n_obs_gm):
        # Calcul de la prime de risque
        if risk_measure == "Variance (σₜ²)":
            risk_premium = lambda_gm * sig2_gm[t]
        else:  # Écart-type
            risk_premium = lambda_gm * np.sqrt(sig2_gm[t])

        # Rendement avec prime de risque
        eps_gm[t] = np.sqrt(sig2_gm[t]) * np.random.normal(0, 1)
        y_gm[t] = mu_gm + risk_premium + eps_gm[t]

        # Mise à jour de la variance pour t+1
        if t < n_obs_gm - 1:
            sig2_gm[t + 1] = omega_gm + alpha_gm * eps_gm[t] ** 2 + beta_gm * sig2_gm[t]

    sig_gm = np.sqrt(sig2_gm)

    # Calcul de la prime de risque
    if risk_measure == "Variance (σₜ²)":
        risk_prem_series = lambda_gm * sig2_gm
    else:
        risk_prem_series = lambda_gm * sig_gm

    with col2:
        # Graphiques
        fig = make_subplots(
            rows=4, cols=1,
            subplot_titles=("Rendements totaux (yₜ)",
                            "Décomposition : Rendement de base + Prime de risque",
                            "Volatilité Conditionnelle (σₜ)",
                            "Relation Risque-Rendement"),
            vertical_spacing=0.08,
            row_heights=[0.25, 0.25, 0.25, 0.25]
        )

        # Rendements totaux
        fig.add_trace(go.Scatter(
            x=list(range(n_obs_gm)),
            y=y_gm * 100,
            mode='lines',
            name='Rendement total',
            line=dict(color='blue', width=1)
        ), row=1, col=1)

        # Décomposition
        fig.add_trace(go.Scatter(
            x=list(range(n_obs_gm)),
            y=[mu_gm * 100] * n_obs_gm,
            mode='lines',
            name='μ (base)',
            line=dict(color='green', width=2, dash='dash')
        ), row=2, col=1)

        fig.add_trace(go.Scatter(
            x=list(range(n_obs_gm)),
            y=risk_prem_series * 100,
            mode='lines',
            name='λ·Risk (prime)',
            line=dict(color='orange', width=2)
        ), row=2, col=1)

        # Volatilité
        fig.add_trace(go.Scatter(
            x=list(range(n_obs_gm)),
            y=sig_gm * 100,
            mode='lines',
            name='Volatilité',
            line=dict(color='red', width=1.5)
        ), row=3, col=1)

        # Nuage de points : Risque vs Rendement
        fig.add_trace(go.Scatter(
            x=sig_gm * 100,
            y=y_gm * 100,
            mode='markers',
            name='Points (σₜ, yₜ)',
            marker=dict(color='purple', size=3, opacity=0.5)
        ), row=4, col=1)

        # Régression linéaire pour visualiser la relation
        from scipy.stats import linregress

        slope, intercept, r_value, p_value, std_err = linregress(sig_gm, y_gm)
        line_y = slope * sig_gm + intercept

        fig.add_trace(go.Scatter(
            x=sig_gm * 100,
            y=line_y * 100,
            mode='lines',
            name=f'Régression (R²={r_value ** 2:.3f})',
            line=dict(color='red', width=2, dash='dash')
        ), row=4, col=1)

        fig.update_layout(height=1100, showlegend=True, title_text="Simulation GARCH-M")
        fig.update_yaxes(title_text="Rendement (%)", row=1, col=1)
        fig.update_yaxes(title_text="Composantes (%)", row=2, col=1)
        fig.update_yaxes(title_text="Volatilité (%)", row=3, col=1)
        fig.update_xaxes(title_text="Volatilité σₜ (%)", row=4, col=1)
        fig.update_yaxes(title_text="Rendement yₜ (%)", row=4, col=1)

        st.plotly_chart(fig, use_container_width=True)

    # Statistiques
    st.markdown("### 📊 Statistiques de la Simulation")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Rendement moyen", f"{np.mean(y_gm) * 100:.3f}%")
        st.metric("Rendement min", f"{np.min(y_gm) * 100:.2f}%")

    with col2:
        st.metric("Rendement max", f"{np.max(y_gm) * 100:.2f}%")
        st.metric("Écart-type rendements", f"{np.std(y_gm) * 100:.3f}%")

    with col3:
        st.metric("Prime de risque moy.", f"{np.mean(risk_prem_series) * 100:.3f}%")
        st.metric("Volatilité moyenne", f"{np.mean(sig_gm) * 100:.3f}%")

    with col4:
        corr = np.corrcoef(sig_gm, y_gm)[0, 1]
        st.metric("Corrélation (σₜ, yₜ)", f"{corr:.3f}")
        st.metric("R² régression", f"{r_value ** 2:.3f}")

    # Interprétation
    st.markdown("""
    **💡 Interprétation des résultats :**
    - Si λ > 0 et corrélation positive → Les investisseurs exigent une prime pour le risque
    - Plus la volatilité est élevée, plus le rendement espéré augmente
    - Le R² mesure la qualité de la relation linéaire risque-rendement
    """)

    # Applications
    st.markdown("### 🎯 Applications du GARCH-M")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="concept-box">
        <h4>✅ Applications pratiques :</h4>
        <ul>
            <li>📈 <strong>Finance d'entreprise</strong> : Calcul du coût du capital ajusté au risque</li>
            <li>💼 <strong>Gestion de portefeuille</strong> : Optimisation risque-rendement</li>
            <li>📊 <strong>Pricing d'actifs</strong> : Évaluation avec prime de risque temporelle</li>
            <li>🔍 <strong>Analyse de marchés</strong> : Test de la relation risque-rendement</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="info-box">
        <h4>⚠️ Limites et considérations :</h4>
        <ul>
            <li>Suppose une relation linéaire risque-rendement</li>
            <li>Le signe de λ doit être cohérent économiquement</li>
            <li>Peut être combiné avec TGARCH-M ou EGARCH-M</li>
            <li>Estimation plus complexe (2 équations simultanées)</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)

# ============================================================================
# SECTION 6 : SIMULATION INTERACTIVE
# ============================================================================
elif section == "🎮 Simulation Interactive":
    st.markdown('<p class="section-title">🎮 Simulation Interactive : Comparaison des Modèles</p>',
                unsafe_allow_html=True)

    st.markdown("""
    <div class="concept-box">
    <h3>🎯 Laboratoire de Simulation</h3>
    <p>Comparez différents modèles de volatilité et explorez leur comportement !</p>
    </div>
    """, unsafe_allow_html=True)

    # Choix du modèle
    st.markdown("### 1️⃣ Choisissez les modèles à comparer")

    col1, col2, col3 = st.columns(3)

    with col1:
        model1 = st.checkbox("GARCH(1,1)", value=True, key="comp_garch")
    with col2:
        model2 = st.checkbox("TGARCH(1,1)", value=True, key="comp_tgarch")
    with col3:
        model3 = st.checkbox("EGARCH(1,1)", value=True, key="comp_egarch")

    if not any([model1, model2, model3]):
        st.warning("⚠️ Veuillez sélectionner au moins un modèle !")
        st.stop()

    # Paramètres communs
    st.markdown("### 2️⃣ Paramètres de Simulation")

    col1, col2 = st.columns(2)

    with col1:
        n_sim = st.slider("Nombre d'observations", 500, 5000, 2000, 100, key="sim_n")
        seed_val = st.number_input("Graine aléatoire (reproductibilité)", 0, 9999, 42, key="sim_seed")

    with col2:
        shock_type = st.selectbox("Type de chocs",
                                  ["Normal", "Student-t (queues épaisses)", "Skew-Normal (asymétrique)"],
                                  key="sim_shock")
        if shock_type == "Student-t (queues épaisses)":
            df_student = st.slider("Degrés de liberté", 3, 30, 5, key="sim_df")

    # Paramètres spécifiques
    st.markdown("### 3️⃣ Paramètres des Modèles")

    tabs = st.tabs(["GARCH", "TGARCH", "EGARCH"])

    with tabs[0]:
        if model1:
            col1, col2, col3 = st.columns(3)
            with col1:
                omega_g = st.number_input("ω (GARCH)", 0.001, 0.1, 0.01, 0.001, key="sim_omega_g", format="%.4f")
            with col2:
                alpha_g = st.number_input("α (GARCH)", 0.0, 0.5, 0.1, 0.01, key="sim_alpha_g", format="%.2f")
            with col3:
                beta_g = st.number_input("β (GARCH)", 0.0, 0.99, 0.85, 0.01, key="sim_beta_g", format="%.2f")

            persist_g = alpha_g + beta_g
            st.info(
                f"Persistance GARCH : {persist_g:.3f} {'✅ Stationnaire' if persist_g < 1 else '⚠️ Non-stationnaire'}")

    with tabs[1]:
        if model2:
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                omega_t = st.number_input("ω (TGARCH)", 0.001, 0.1, 0.01, 0.001, key="sim_omega_t", format="%.4f")
            with col2:
                alpha_t = st.number_input("α (TGARCH)", 0.0, 0.5, 0.05, 0.01, key="sim_alpha_t", format="%.2f")
            with col3:
                gamma_t = st.number_input("γ (TGARCH)", 0.0, 0.5, 0.15, 0.01, key="sim_gamma_t", format="%.2f")
            with col4:
                beta_t = st.number_input("β (TGARCH)", 0.0, 0.99, 0.85, 0.01, key="sim_beta_t", format="%.2f")

            st.info(
                f"Impact choc négatif : {alpha_t + gamma_t:.3f} vs positif : {alpha_t:.3f} → Différence : {gamma_t:.3f}")

    with tabs[2]:
        if model3:
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                omega_e = st.number_input("ω (EGARCH)", -2.0, 0.0, -0.5, 0.1, key="sim_omega_e", format="%.2f")
            with col2:
                alpha_e = st.number_input("α (EGARCH)", 0.0, 0.5, 0.2, 0.01, key="sim_alpha_e", format="%.2f")
            with col3:
                gamma_e = st.number_input("γ (EGARCH)", -0.5, 0.5, -0.15, 0.01, key="sim_gamma_e", format="%.2f")
            with col4:
                beta_e = st.number_input("β (EGARCH)", 0.0, 0.99, 0.95, 0.01, key="sim_beta_e", format="%.2f")

            st.info(f"Impact choc négatif unitaire : {alpha_e - gamma_e:.3f} vs positif : {alpha_e + gamma_e:.3f}")

    # Bouton de simulation
    if st.button("🚀 Lancer la Simulation", type="primary", key="run_sim"):

        np.random.seed(seed_val)

        # Génération des chocs
        if shock_type == "Normal":
            z = np.random.normal(0, 1, n_sim)
        elif shock_type == "Student-t (queues épaisses)":
            z = np.random.standard_t(df_student, n_sim) / np.sqrt(df_student / (df_student - 2))
        else:  # Skew-Normal
            from scipy.stats import skewnorm

            z = skewnorm.rvs(-5, size=n_sim)
            z = (z - z.mean()) / z.std()

        results = {}

        # Simulation GARCH
        if model1:
            eps_g = np.zeros(n_sim)
            sig2_g = np.zeros(n_sim)
            sig2_g[0] = omega_g / (1 - alpha_g - beta_g) if (alpha_g + beta_g) < 1 else omega_g

            for t in range(1, n_sim):
                sig2_g[t] = omega_g + alpha_g * eps_g[t - 1] ** 2 + beta_g * sig2_g[t - 1]
                eps_g[t] = np.sqrt(sig2_g[t]) * z[t]

            results['GARCH'] = {'returns': eps_g, 'volatility': np.sqrt(sig2_g)}

        # Simulation TGARCH
        if model2:
            eps_t = np.zeros(n_sim)
            sig2_t = np.zeros(n_sim)
            sig2_t[0] = omega_t / (1 - alpha_t - 0.5 * gamma_t - beta_t) if (
                                                                                        alpha_t + 0.5 * gamma_t + beta_t) < 1 else omega_t

            for t in range(1, n_sim):
                ind = 1 if eps_t[t - 1] < 0 else 0
                sig2_t[t] = omega_t + alpha_t * eps_t[t - 1] ** 2 + gamma_t * eps_t[t - 1] ** 2 * ind + beta_t * sig2_t[
                    t - 1]
                eps_t[t] = np.sqrt(sig2_t[t]) * z[t]

            results['TGARCH'] = {'returns': eps_t, 'volatility': np.sqrt(sig2_t)}

        # Simulation EGARCH
        if model3:
            eps_e = np.zeros(n_sim)
            ln_sig2_e = np.zeros(n_sim)
            ln_sig2_e[0] = omega_e / (1 - beta_e)

            for t in range(1, n_sim):
                z_prev = eps_e[t - 1] / np.exp(0.5 * ln_sig2_e[t - 1]) if ln_sig2_e[t - 1] > -10 else eps_e[t - 1]
                ln_sig2_e[t] = omega_e + beta_e * ln_sig2_e[t - 1] + alpha_e * np.abs(z_prev) + gamma_e * z_prev
                eps_e[t] = np.exp(0.5 * ln_sig2_e[t]) * z[t]

            results['EGARCH'] = {'returns': eps_e, 'volatility': np.exp(0.5 * ln_sig2_e)}

        # Visualisation
        st.markdown("### 📊 Résultats de la Simulation")

        # Graphique 1 : Rendements
        fig1 = go.Figure()
        colors = {'GARCH': 'blue', 'TGARCH': 'red', 'EGARCH': 'green'}

        for model_name, data in results.items():
            fig1.add_trace(go.Scatter(
                x=list(range(n_sim)),
                y=data['returns'],
                mode='lines',
                name=f"{model_name} rendements",
                line=dict(color=colors[model_name], width=1),
                opacity=0.7
            ))

        fig1.update_layout(
            title="Comparaison des Rendements",
            xaxis_title="Temps",
            yaxis_title="Rendements",
            height=500,
            hovermode='x unified'
        )

        st.plotly_chart(fig1, use_container_width=True)

        # Graphique 2 : Volatilités
        fig2 = go.Figure()

        for model_name, data in results.items():
            fig2.add_trace(go.Scatter(
                x=list(range(n_sim)),
                y=data['volatility'],
                mode='lines',
                name=f"{model_name} volatilité",
                line=dict(color=colors[model_name], width=2)
            ))

        fig2.update_layout(
            title="Comparaison des Volatilités Conditionnelles",
            xaxis_title="Temps",
            yaxis_title="Volatilité (σₜ)",
            height=500,
            hovermode='x unified'
        )

        st.plotly_chart(fig2, use_container_width=True)

        # Graphique 3 : Distributions
        fig3 = go.Figure()

        for model_name, data in results.items():
            fig3.add_trace(go.Histogram(
                x=data['returns'],
                name=model_name,
                opacity=0.6,
                nbinsx=50
            ))

        fig3.update_layout(
            title="Distribution des Rendements",
            xaxis_title="Rendements",
            yaxis_title="Fréquence",
            barmode='overlay',
            height=500
        )

        st.plotly_chart(fig3, use_container_width=True)

        # Statistiques comparatives
        st.markdown("### 📈 Statistiques Comparatives")

        stats_data = []
        for model_name, data in results.items():
            returns = data['returns']
            vol = data['volatility']

            stats_data.append({
                'Modèle': model_name,
                'Moyenne rendement': f"{np.mean(returns):.6f}",
                'Std rendement': f"{np.std(returns):.4f}",
                'Min rendement': f"{np.min(returns):.4f}",
                'Max rendement': f"{np.max(returns):.4f}",
                'Skewness': f"{pd.Series(returns).skew():.3f}",
                'Kurtosis': f"{pd.Series(returns).kurtosis():.3f}",
                'Volatilité moy.': f"{np.mean(vol):.4f}",
                'Volatilité max': f"{np.max(vol):.4f}"
            })

        df_stats = pd.DataFrame(stats_data)
        st.dataframe(df_stats, use_container_width=True, hide_index=True)

        # Graphique 4 : News Impact Curves
        st.markdown("### 📉 Courbes d'Impact des Nouvelles (News Impact Curves)")

        shock_range = np.linspace(-3, 3, 200)

        fig4 = go.Figure()

        if model1:  # GARCH
            garch_impact = alpha_g * shock_range ** 2
            fig4.add_trace(go.Scatter(
                x=shock_range,
                y=garch_impact,
                mode='lines',
                name='GARCH',
                line=dict(color='blue', width=2)
            ))

        if model2:  # TGARCH
            tgarch_impact = np.where(shock_range < 0,
                                     (alpha_t + gamma_t) * shock_range ** 2,
                                     alpha_t * shock_range ** 2)
            fig4.add_trace(go.Scatter(
                x=shock_range,
                y=tgarch_impact,
                mode='lines',
                name='TGARCH',
                line=dict(color='red', width=2)
            ))

        if model3:  # EGARCH
            egarch_impact = alpha_e * np.abs(shock_range) + gamma_e * shock_range
            fig4.add_trace(go.Scatter(
                x=shock_range,
                y=egarch_impact,
                mode='lines',
                name='EGARCH',
                line=dict(color='green', width=2)
            ))

        fig4.update_layout(
            title="News Impact Curves - Réponse de la variance aux chocs",
            xaxis_title="Choc (εₜ₋₁)",
            yaxis_title="Contribution à la variance future",
            height=500,
            hovermode='x unified'
        )

        st.plotly_chart(fig4, use_container_width=True)

        # Téléchargement des données
        st.markdown("### 💾 Téléchargement des Données")

        for model_name, data in results.items():
            df_export = pd.DataFrame({
                'temps': range(n_sim),
                'rendements': data['returns'],
                'volatilite': data['volatility'],
                'variance': data['volatility'] ** 2
            })

            csv = df_export.to_csv(index=False)
            st.download_button(
                label=f"📥 Télécharger données {model_name}",
                data=csv,
                file_name=f"simulation_{model_name.lower()}.csv",
                mime="text/csv",
                key=f"download_{model_name}"
            )

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; padding: 20px; background-color: #f0f2f6; border-radius: 10px;'>
    <h4>📚 Application Pédagogique d'Économétrie de la Finance</h4>
    <p><strong>Chapitre 03 : L'Hétéroscédasticité Conditionnelle</strong></p>
    <p style='font-style: italic;'>Créée par Dr Hocine Belhimer</p>
    <p style='font-size: 0.9em; color: #666;'>
        Pour toute question ou suggestion : hocine.belhimer@university.edu
    </p>
    <p style='font-size: 0.8em; color: #999;'>
        © 2025 - Application éducative sous licence académique
    </p>
</div>
""", unsafe_allow_html=True)