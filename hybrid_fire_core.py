import numpy as np
import networkx as nx

class WildfireOntologyIntegrator:
    """
    Гибридное интеллектуальное пространство (Онтология Лина + Векторное сходство)
    для адаптивного взвешивания физического СДУ и глубокой нейросети (ResMLP).
    """
    def __init__(self, onto_weight: float = 0.45, beta: float = 6.5, gamma: float = 0.50):
        self.onto_weight = onto_weight
        self.beta = beta
        self.gamma = gamma
        self.graph = self._build_taxonomy()
        self.ic_scores = self._compute_ic()

        # Прототипы в пространстве [Temp_norm, -Humidity_norm, VPD_norm, LogLag1_norm, FRP_norm]
        self.prototypes = {
            "WetCalm (Влажный фон)":        np.array([-0.85, -0.90, -0.85, -0.80, -0.75]),
            "Moderate (Умеренный режим)":   np.array([ 0.05, -0.10, -0.10, -0.15, -0.15]),
            "DroughtCluster (Засуха+очаг)": np.array([ 0.90,  0.85,  0.95,  0.90,  0.75]),
            "MegaFireShock (Каскадный шок)":np.array([ 1.25,  1.20,  1.40,  1.55,  1.60]),
        }
        # Доверие интерпретируемому физическому СДУ в каждом узле таксономии
        self.sde_trust = {
            "WetCalm (Влажный фон)":        0.90,
            "Moderate (Умеренный режим)":   0.75,
            "DroughtCluster (Засуха+очаг)": 0.40,
            "MegaFireShock (Каскадный шок)":0.15,
        }

    def _build_taxonomy(self):
        G = nx.DiGraph()
        G.add_edges_from([
            ("FireEcosystemState", "SubCriticalState"),
            ("FireEcosystemState", "CriticalCascadeState"),
            ("SubCriticalState", "WetCalm (Влажный фон)"),
            ("SubCriticalState", "Moderate (Умеренный режим)"),
            ("CriticalCascadeState", "DroughtCluster (Засуха+очаг)"),
            ("CriticalCascadeState", "MegaFireShock (Каскадный шок)"),
        ])
        return G

    def _compute_ic(self):
        leaves = [n for n in self.graph.nodes if self.graph.out_degree(n) == 0]
        total = len(leaves)
        ic = {}
        for node in self.graph.nodes:
            desc = nx.descendants(self.graph, node) | {node}
            n_l = len([d for d in desc if d in leaves])
            ic[node] = -np.log(max(n_l / total, 1e-5)) + 0.1
        return ic

    def lin_similarity(self, c1: str, c2: str) -> float:
        if c1 == c2:
            return 1.0
        anc1 = nx.ancestors(self.graph, c1) | {c1}
        anc2 = nx.ancestors(self.graph, c2) | {c2}
        lcs = max(anc1 & anc2, key=lambda n: self.ic_scores[n])
        denom = self.ic_scores[c1] + self.ic_scores[c2]
        return (2.0 * self.ic_scores[lcs]) / denom if denom > 0 else 0.0

    def compute_alpha_and_regimes(self, X_scaled: np.ndarray, feat_cols: list):
        """
        Вычисляет вектор динамического доверия alpha(t) к физическому СДУ
        и определяет доминирующий узел онтологии для каждого кластера H3.
        """
        idx_t = feat_cols.index("temp")
        idx_h = feat_cols.index("humidity")
        idx_v = feat_cols.index("vpd_proxy")
        idx_l = feat_cols.index("log_lag1")
        idx_f = feat_cols.index("lag1_frp")

        vecs = np.column_stack([
            X_scaled[:, idx_t],
            -X_scaled[:, idx_h],
            X_scaled[:, idx_v],
            X_scaled[:, idx_l],
            X_scaled[:, idx_f],
        ])

        alphas = np.zeros(len(vecs), dtype=np.float32)
        regimes = []

        for i, x in enumerate(vecs):
            norm_x = np.linalg.norm(x) + 1e-8
            vec_scores = {}
            for name, proto in self.prototypes.items():
                cos_sim = np.dot(x, proto) / (norm_x * np.linalg.norm(proto))
                vec_scores[name] = 0.5 * (cos_sim + 1.0)

            dom = max(vec_scores, key=vec_scores.get)
            regimes.append(dom)

            w_trust, tot_s = 0.0, 0.0
            for name in self.prototypes:
                sim_o = self.lin_similarity(dom, name)
                h_sc = self.onto_weight * sim_o + (1.0 - self.onto_weight) * vec_scores[name]
                w_trust += self.sde_trust[name] * h_sc
                tot_s += h_sc

            avg_trust = w_trust / (tot_s + 1e-8)
            alphas[i] = 1.0 / (1.0 + np.exp(-self.beta * (avg_trust - self.gamma)))

        return alphas, regimes

def symbolic_spatial_sde_predict(df_features, n_mc: int = 50, seed: int = 42):
    """
    Символьно-физический контур (стохастическое уравнение потенциала возгорания):
    учитывает дефицит давления пара (VPD), скорость ветра, осадки и пространственную диффузию H3.
    """
    rng = np.random.default_rng(seed)
    vpd = df_features["vpd_proxy"].values
    wind = df_features["wind"].values
    precip = df_features["precip"].values
    lag1 = df_features["log_lag1"].values
    lag2 = df_features["log_lag2"].values

    # Равновесный физический потенциал возгорания
    h_eq = (0.14 * vpd * (1.0 + 0.03 * wind) / (1.0 + 0.8 * precip)) + 0.65 * lag1 + 0.25 * lag2
    dt = 0.05
    noise = rng.normal(0.0, 1.0, size=(n_mc, len(h_eq))) * np.sqrt(dt) * (0.22 + 0.10 * np.sqrt(np.maximum(h_eq, 0.0)))
    mc_h = np.maximum(h_eq[None, :] + noise, 0.0)

    mc_probs = 1.0 / (1.0 + np.exp(-1.35 * (mc_h - 1.65)))
    return np.mean(mc_probs, axis=0), np.std(mc_probs, axis=0)

def quantile_normalize(target: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Адаптивная квантильная нормализация шкал СДУ и нейросети (Лемма 1)."""
    n = len(reference)
    ranks = np.array([np.sum(reference <= v) for v in target]) / (n + 1.0)
    ranks = np.clip(ranks, 0.001, 0.999)
    return np.quantile(reference, ranks)
