import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import ndcg_score


def calculate_mrr(y_true):
    """Oblicza Reciprocal Rank dla trafienia w najwyższą klasę priorytetu."""
    max_val = np.max(y_true)
    for rank, val in enumerate(y_true, start=1):
        if val == max_val:
            return 1.0 / rank
    return 0.0


def count_inversions(y_true):
    """Zlicza ile razy w kolejce FIFO element o NIŻSZYM priorytecie stoi PRZED elementem o WYŻSZYM priorytecie."""
    inversions = 0
    n = len(y_true)
    for i in range(n):
        for j in range(i + 1, n):
            if y_true[i] < y_true[j]:
                inversions += 1
    return inversions


def main():
    print("=" * 80)
    print(" 🛠️  INTERAKTYWNY AUDYT BASE FIFO - MANUALNA OCENA EXPERCKA (N=20)")
    print("=" * 80 + "\n")

    # 1. Wczytanie danych
    file_path = "github_prs_llm_wariant_d.csv"
    try:
        df = pd.read_csv(file_path, index_col=0)
    except Exception as e:
        print(f"❌ Błąd wczytywania pliku '{file_path}': {e}")
        return

    df["created_at"] = pd.to_datetime(df["created_at"])

    # Wybór najbardziej aktywnego repozytorium i sortowanie FIFO
    top_repo = df["repo"].value_counts().index[0]
    repo_df = (
        df[df["repo"] == top_repo].sort_values("created_at").reset_index(drop=True)
    )

    length = len(repo_df)
    if length < 20:
        length = len(repo_df)
    else:
        length = 20
    print(f"📌 Wybrane repozytorium do audytu: '{top_repo}'")
    print(f"📌 Przetwarzanie pierwszych {length} PR-ów w czystej kolejności FIFO...\n")

    sample = repo_df.iloc[:length].copy()

    class_labels = {
        3: "P0 (Krytyczny)",
        2: "P1 (Ważny)",
        1: "P2 (Średni)",
        0: "P3 (Niski)",
    }
    user_ratings = []

    # 2. Pętla interaktywnej oceny
    for idx, row in sample.iterrows():
        fifo_pos = idx + 1
        print("=" * 80)
        print(f"📦 PR #{fifo_pos} z {length}  |  [Pozycja w kolejce FIFO: #{fifo_pos}]")
        print(f"📅 Data utworzenia: {row['created_at']}")
        print(f"📝 Tytuł PR:       {row.get('pr_title', 'Brak')}")
        print(
            f"📊 Zmiany w kodzie: +{row.get('additions', 0)} / -{row.get('deletions', 0)} linii"
            f" | Pliki: {row.get('changed_files', 0)} i nazwy plików: {row.get("file_paths_list", "")} | Commity:"
            f" {row.get('commits_count', 0)}"
        )

        body = str(row.get("pr_body", "")).strip()
        body_snippet = (
            (body[:350] + "...")
            if len(body) > 350
            else (body if body else "[Brak opisu]")
        )
        print(f"📄 Opis PR:\n{body_snippet}\n")

        # Pobieranie oceny od użytkownika
        while True:
            val = input(
                "👉 Podaj Twój priorytet dla tego PR [3=P0 (Krytyczny), 2=P1 (Ważny),"
                " 1=P2 (Średni), 0=P3 (Niski)]: "
            ).strip()
            if val.upper() in ["P0", "3"]:
                rating = 3
                break
            elif val.upper() in ["P1", "2"]:
                rating = 2
                break
            elif val.upper() in ["P2", "1"]:
                rating = 1
                break
            elif val.upper() in ["P3", "0"]:
                rating = 0
                break
            else:
                print(
                    "⚠️ Niepoprawna wartość. Wpisz 0, 1, 2, 3 lub symbol P0, P1, P2,"
                    " P3."
                )

        user_ratings.append(rating)
        print(f"✅ Zapisano Twoją ocenę: {class_labels[rating]}\n")

    sample["user_priority"] = user_ratings

    # 3. Podsumowanie i zestawienie wyników
    print("\n" + "=" * 80)
    print("📊 PODSUMOWANIE EXPERCKIEJ OCENY AUDYTU vs BASE FIFO & GROUND TRUTH")
    print("=" * 80)

    comparison_table = pd.DataFrame(
        {
            "Poz. FIFO": range(1, length + 1),
            "Tytuł PR": sample["pr_title"].str.slice(0, 32),
            "Twoja Ocena": [class_labels[r] for r in user_ratings],
            "Ground Truth w Bazie": [
                class_labels.get(gt, str(gt)) for gt in sample["gt_class_num"]
            ],
            "Pioretyzacja LLMu (Wariant D)": [
                class_labels.get(gt, str(gt)) for gt in sample["llm_pred_class_num"]
            ],
        }
    )
    print(comparison_table.to_string(index=False))
    print("\n" + "-" * 80)

    # Metryki oceniane względem Twojej oceny jako wzorca idealnego
    y_user = np.array(user_ratings)
    y_gt = sample["gt_class_num"].values

    mrr_user = calculate_mrr(y_user)
    inv_user = count_inversions(y_user)
    max_inv = (length * (length - 1)) // 2

    ndcg5_user = ndcg_score([y_user], [list(range(length, 0, -1))], k=5)
    ndcg10_user = ndcg_score([y_user], [list(range(length, 0, -1))], k=10)

    rho_user_gt, _ = (
        spearmanr(y_user, y_gt) if len(np.unique(y_user)) > 1 else (0.0, 1.0)
    )

    print("📈 JAKOŚĆ KOLEJKI FIFO W ŚWIETLE TWOJEJ EXPERCKIEJ OCENY:")
    print(
        f"• NDCG@5 dla FIFO:                   {ndcg5_user:.4f} (jak dobrze"
        " czołówka FIFO odzwierciedla Twój priorytet)"
    )
    print(f"• NDCG@10 dla FIFO:                  {ndcg10_user:.4f}")
    print(
        f"• MRR dla FIFO:                      {mrr_user:.4f} (pozycja pierwszego"
        " najpilniejszego PR wg Ciebie)"
    )
    print(
        f"• Liczba inwersji błędnych w FIFO:   {inv_user} z {max_inv} możliwych"
        f" ({round(inv_user/max_inv*100, 1)}%)"
    )
    print(f"• Korelacja Twojej oceny z Ground Truth: {rho_user_gt:+.4f} (Spearman)")
    print("=" * 80)


if __name__ == "__main__":
    main()
