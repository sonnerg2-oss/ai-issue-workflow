# GitHub Models & GitHub Actions — Otomatik AI Issue Analizi

Bu paket, GitHub deponuzda yeni bir Issue açıldığında **GitHub Models** üzerinden ücretsiz olarak otomatik teknik analiz yapıp Issue altına yorum ekleyen hazır iş akışını içerir.

## Paket İçeriği

- `.github/workflows/ai-issue-ozet.yml` — Issue açıldığında tetiklenen GitHub Actions iş akışı.
- `README.md` — Kurulum ve kullanım kılavuzu.

## Kurulum Adımları

1. ZIP dosyasını yerel GitHub deponuzun **kök dizinine (root)** çıkarın.
   - `.github/workflows/ai-issue-ozet.yml` dosyasının doğru klasör yapısında olduğundan emin olun.
2. Değişiklikleri GitHub'a gönderin:
   ```bash
   git add .github/workflows/ai-issue-ozet.yml
   git commit -m "Add GitHub Models AI issue analysis workflow"
   git push
   ```
3. Deponuzda yeni bir **Issue** açarak iş akışını test edin. Birkaç saniye içinde **Actions** sekmesinde çalışmayı ve Issue altında yapay zeka yorumunu göreceksiniz.

## Özelleştirme

- **Model Değiştirme:** `ai-issue-ozet.yml` içindeki `--arg model "openai/gpt-4o-mini"` satırını GitHub Models kataloğundaki başka bir model kimliğiyle (örneğin `meta/llama-3.3-70b-instruct`) değiştirebilirsiniz.
- **Prompt Düzenleme:** `--arg system` ve `USER_PROMPT` alanlarını projenizin ihtiyaçlarına göre güncelleyebilirsiniz.

## Sık Karşılaşılan Hatalar

- **403 Forbidden:** `permissions` altında `models: read` izninin bulunduğundan ve repo ayarlarında (*Settings > Actions > General > Workflow permissions*) izinlerin kısıtlanmadığından emin olun.
- **413 Payload Too Large:** Çok uzun Issue metinleri ücretsiz katman giriş token sınırını (~8.000 token) aşabilir.
