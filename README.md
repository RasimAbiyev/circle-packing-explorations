# Daire Paketleme Denemeleri (Circle Packing Explorations)

Bu depo, "N adet çemberi bir birim kareye, yarıçaplarının toplamını maksimize
edecek şekilde yerleştirme" probleminin iki farklı N değeri için yapılmış
bağımsız bir hesaplama denemesini içerir.

**Bu bir bilimsel keşif ya da dünya rekoru iddiası DEĞİLDİR.** Aşağıda tam
olarak ne yapıldığı, hangi sonuçların bilinen rekorlarla karşılaştırıldığı,
hangilerinin karşılaştırılamadığı ve neden, açıkça belirtilmiştir.

## Problem Tanımı

N tane çemberi (merkez + yarıçap serbest) birim bir karenin içine,
- birbirleriyle çakışmayacak
- karenin sınırlarını taşmayacak

şekilde yerleştirip, yarıçapların toplamını (Σr_i) maksimize etmek.

Bu, [AlphaEvolve (Google DeepMind, 2025)](https://arxiv.org/abs/2506.13131) ve
takip eden çalışmaların (ShinkaEvolve, ThetaEvolve, vb.) N=26 ve N=32 için
standart karşılaştırma metriği olarak kullandığı problemdir.

## Yöntem

Basit ve şeffaf: `scipy.optimize.minimize` (SLSQP) ile çoklu rastgele
başlangıç noktasından yerel optimizasyon, ardından en iyi sonucu alıp
üzerine küçük/büyük rastgele sarsıntılar uygulayıp yeniden optimize etme
("basin-hopping" tarzı iyileştirme). Kullanılan yapay zeka (LLM) sadece
kodu yazmak ve süreci yönetmek için kullanıldı — AlphaEvolve'un yaptığı gibi
algoritmanın kendisini evrimleştiren bir sistem DEĞİLDİR.

Detaylar için `code/` klasörüne bakın.

## Sonuçlar

### N = 26 (yoğun rekabet edilen, iyi belgelenmiş bir karşılaştırma noktası)

| Kaynak | Σr |
|---|---|
| Friedman, 2012 (insan tarafından bulunmuş) | 2.634000 |
| **Bu depo (SLSQP + basin-hopping)** | **2.632342** |
| AlphaEvolve, 2025 | 2.635863 |
| ShinkaEvolve, 2025 (en güncel bilinen rekor) | 2.635983 |

Bilinen insan rekorunun **%99.94**'üne ulaşıldı, ancak geçilemedi.
Bu, N=26'nın literatürde en çok çalışılmış, en rekabetçi konfigürasyonlardan
biri olmasından kaynaklanıyor — burada "rekor kırmak" gerçekçi bir hedef
değildi, amaç yöntemi dürüstçe test etmekti.

![N=26 packing](results/circle_packing_n26.png)

### N = 50 (literatürde yayınlanmış bir kayıt bulunamadı)

| Kaynak | Σr |
|---|---|
| **Bu depo (SLSQP + basin-hopping)** | **3.645852** |

**Önemli not:** Bu sayı için karşılaştırılacak yayınlanmış bir kayıt
bulamadık (arama tarihinde). Bu, **"dünyada ilk"** anlamına gelmez —
sadece **"bu depoyu hazırlayan kişilerin yaptığı aramada bir kayda
rastlanmadı"** anlamına gelir. Başka biri bunu daha önce, yayınlamadan
hesaplamış olabilir. Bu sonucu **bağımsız, doğrulanabilir bir hesaplama**
olarak sunuyoruz — "kayıt" ya da "keşif" olarak değil.

![N=50 packing](results/circle_packing_n50.png)

### N = 104 (Packomania'nın tablosunda hiç kaydı olmayan bir aralık)

Packomania'nın "unequal circles in a square, maximize sum of radii" tablosu
([csqv](https://www.packomania.com/csqv/csqv.html)) N=1'den N=100'e kadar
**tam**, ama sonrasında sadece belirli simetrik N değerlerine
(113, 145, 181, ...) atlıyor — ve tablonun küratörü (Eckard Specht) bu
noktalar için bizzat "**bunlar rekordan uzak, sadece güzel görünsün diye**"
notunu düşmüş. N=104, bu aralıkta **hiç kayıt bulunmayan** bir sayı.

| Kaynak | Σr |
|---|---|
| Packomania (csqv tablosu) | *kayıt yok* |
| **Bu depo (SLSQP + basin-hopping, vektörize)** | **5.312597** |

Bu, önceki iki denemeden (N=26, N=50) niteliksel olarak farklı bir durum:
orada "kayıt var, biz altına düştük" diyorduk. Burada en yetkili, aktif
küratörlü kaynakta bu N için **hiçbir girişim kayıtlı değil**. Yine de
"dünyada ilk" diyemeyiz — biri bunu yayınlamadan hesaplamış olabilir — ama
elimizdeki en güvenilir kaynağa göre bir boşluk dolduruyoruz.

![N=104 packing](results/circle_packing_n104.png)

**Gönderim dosyası:** `results/csqv104.pck` — Packomania'nın istediği formatta
hazırlanmış, gerçekten [Eckard Specht'e](mailto:eckard.specht@ovgu.de)
gönderilebilir durumda. Koordinatlar onların merkezi-(0,0) sistemine
dönüştürülmüş ve artan yarıçapa göre sıralanmıştır.

### N = 110 ve N = 120 (aynı boşluk aralığından iki nokta daha)

| N | Σr | Durum |
|---|---|---|
| 110 | 5.451092 | Packomania'da kayıt yok |
| 120 | 5.703544 | Packomania'da kayıt yok |

![N=110 packing](results/circle_packing_n110.png)
![N=120 packing](results/circle_packing_n120.png)

**Gönderim dosyaları:** `results/csqv110.pck`, `results/csqv120.pck` — aynı
formatta, gönderilmeye hazır.

## Dürüstlük Notu

- Sonuçların hiçbiri global optimalliği kanıtlanmış değildir — hepsi yerel
  arama yöntemleriyle bulunmuş, iyi ama kanıtsız çözümlerdir.
- N=50 sonucu birkaç dakikalık hesaplama gücüyle bulunmuştur; AlphaEvolve
  gibi sistemler çok daha büyük ölçekli, çok daha uzun süreli aramalar
  yapmaktadır. Doğrudan karşılaştırma adil değildir.
- Bu depo, "yapay zeka ile matematikte gerçek bir üret-test et-geliştir
  döngüsünün nasıl çalıştığını" göstermeyi amaçlayan eğitici/deneysel bir
  projedir.

## Nasıl Çalıştırılır

```bash
pip install -r requirements.txt
python code/pack_n26.py      # N=26 için ilk çoklu-başlangıç turu
python code/pack_n50.py      # N=50 için ilk çoklu-başlangıç turu
python code/refine_n50.py    # N=50 sonucunu basin-hopping ile iyileştir
```
