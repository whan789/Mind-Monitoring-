import torch
from sklearn.model_selection import train_test_split

if __name__ == "__main__":
    # 임베딩 로드
    train_text_path = "/home/wangan/LLM_text_embedding/embeddings/text_embeddings_Llama3openko8b_train.pt"
    test_text_path = "/home/wangan/LLM_text_embedding/embeddings/text_embeddings_Llama3openko8b_test.pt"
    train_audio_path = "/home/wangan/Embeddings_train/audio/wav2vec2/audio_wav2vec_train_embeddings.pt"
    test_audio_path = "/home/wangan/Embeddings_test/audio/wav2vec2/audio_wav2vec_test_embeddings.pt" 
    train_label_path = "final_data/label_traning.csv"
    test_label_path = "final_data/label_test.csv"

    config = {
    "train_text_path": train_text_path,
    "test_text_path": test_text_path,
    "train_audio_path": train_audio_path,
    "test_audio_path": test_audio_path,
    "train_label_path": "final_data/label_traning.csv",
    "test_label_path": "final_data/label_test.csv",
    "batch_size": 64,
    "feature_dim": 512,
    "num_epochs": 20,
    "learning_rate": 1e-5,
    "contrastive_weight": 0.3,
    "base_model_path": "./models",
    "random_state": 42,
    "test_size": 0.1,
    "modality": "both",  # 'text_only', 'audio_only', 또는 'both'
    "fusion_types": ['transformer', 'concat', 'cross_attention', 'late'],
    }

    # Best Model 저장 경로 생성
    os.makedirs(config["base_model_path"], exist_ok=True)

    # 데이터 로드
    train_text = torch.load(config["train_text_path"]).float()
    test_text = torch.load(config["test_text_path"]).float()
    train_audio = torch.load(config["train_audio_path"]).float()
    test_audio = torch.load(config["test_audio_path"]).float()
    train_labels = torch.tensor(process_labels(config["train_label_path"]).values)
    test_labels = torch.tensor(process_labels(config["test_label_path"]).values)

    # 랜덤 Validation Split
    train_audio_final, val_audio, train_text_final, val_text, train_labels_final, val_labels = train_test_split(
        train_audio, train_text, train_labels, test_size=config["test_size"], random_state=config["random_state"]
    )

    # 데이터 정보 출력
    print(f"Dataset sizes:")
    print(f"Train samples: {train_audio_final.shape[0]}")
    print(f"Validation samples: {val_audio.shape[0]}")
    print(f"Test samples: {test_audio.shape[0]}")
    print(f"Number of classes: {len(torch.unique(train_labels_final))}")
    print(f"Audio Input Dimension: {train_audio_final.shape[-1]}")
    print(f"Text Input Dimension: {train_text_final.shape[-1]}")

    # 결과 저장용 딕셔너리
    results = {}

    # 싱글 모달리티 학습
    if config["modality"] in ['text_only', 'audio_only']:
        print(f"\n=== Training with {config['modality']} modality ===")
        model = train_vatt(
            train_audio_embeddings=train_audio_final if config["modality"] == 'audio_only' else None,
            train_text_embeddings=train_text_final if config["modality"] == 'text_only' else None,
            train_labels=train_labels_final,
            val_audio_embeddings=val_audio if config["modality"] == 'audio_only' else None,
            val_text_embeddings=val_text if config["modality"] == 'text_only' else None,
            val_labels=val_labels,
            feature_dim=config["feature_dim"],
            modality=config["modality"],
            num_classes=len(torch.unique(train_labels_final)),
            num_epochs=config["num_epochs"],
            learning_rate=config["learning_rate"],
            batch_size=config["batch_size"],
            contrastive_weight=config["contrastive_weight"]
        )

        # Best Model 저장 및 로드
        best_model_path = os.path.join(config["base_model_path"], f"best_model_{config['modality']}.pth")
        torch.save(model.state_dict(), best_model_path)
        model.load_state_dict(torch.load(best_model_path))

        # 테스트 평가
        test_loader = create_dataloaders(
            train_audio_embeddings=test_audio if config["modality"] == 'audio_only' else None,
            train_text_embeddings=test_text if config["modality"] == 'text_only' else None,
            train_labels=test_labels,
            modality=config["modality"],
            batch_size=config["batch_size"]
        )[0]
        test_loss, test_acc, test_f1 = evaluate(model, test_loader, device='cuda', modality=config["modality"])
        print(f"\nTest Results for {config['modality']} modality:")
        print(f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.4f}, Test F1: {test_f1:.4f}")
        results[config["modality"]] = test_acc

    else:
        # Multimodal 학습
        for fusion_type in config["fusion_types"]:
            print(f"\n=== Training with {fusion_type} fusion ===")
            model = train_vatt(
                train_audio_embeddings=train_audio_final,
                train_text_embeddings=train_text_final,
                train_labels=train_labels_final,
                val_audio_embeddings=val_audio,
                val_text_embeddings=val_text,
                val_labels=val_labels,
                feature_dim=config["feature_dim"],
                fusion_type=fusion_type,
                modality=config["modality"],
                num_classes=len(torch.unique(train_labels_final)),
                num_epochs=config["num_epochs"],
                learning_rate=config["learning_rate"],
                batch_size=config["batch_size"],
                contrastive_weight=config["contrastive_weight"]
            )

            # Best Model 저장 및 로드
            best_model_path = os.path.join(config["base_model_path"], f"best_model_{fusion_type}.pth")
            best_val_loss = float('inf')

            for epoch in range(config["num_epochs"]):  
                train_loss, train_acc = train_epoch(
                    model=model,
                    dataloader=create_dataloaders(
                        train_audio_embeddings=train_audio_final,
                        train_text_embeddings=train_text_final,
                        train_labels=train_labels_final,
                        modality=config["modality"],
                        batch_size=config["batch_size"]
                    )[0],
                    optimizer=torch.optim.AdamW(model.parameters(), lr=config["learning_rate"]),
                    device='cuda',
                    modality=config["modality"],
                    fusion_type=fusion_type,
                    contrastive_weight=config["contrastive_weight"]
                )
                val_loss, val_acc, val_f1 = evaluate(
                    model=model,
                    dataloader=create_dataloaders(
                        train_audio_embeddings=val_audio,
                        train_text_embeddings=val_text,
                        train_labels=val_labels,
                        modality=config["modality"],
                        batch_size=config["batch_size"]
                    )[0],
                    device='cuda',
                    modality=config["modality"]
                )
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    torch.save(model.state_dict(), best_model_path)
                    print(f"New Best Model Saved for {fusion_type} at Epoch {epoch + 1}")

            # Best Model 로드 후 테스트
            model.load_state_dict(torch.load(best_model_path))
            test_loader = create_dataloaders(
                train_audio_embeddings=test_audio,
                train_text_embeddings=test_text,
                train_labels=test_labels,
                modality=config["modality"],
                batch_size=config["batch_size"]
            )[0]
            test_loss, test_acc, test_f1 = evaluate(model, test_loader, device='cuda', modality=config["modality"])
            results[fusion_type] = test_acc
            print(f"\nTest Results for {fusion_type} fusion:")
            print(f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.4f}, Tet F1: {test_f1:.4f}")

        # 최종 결과 출력
        print("\n=== Final Test Accuracies by Fusion Type ===")
        for fusion_type, acc in results.items():
            print(f"{fusion_type.capitalize()} Fusion: Test Acc: {acc:.4f}")
        