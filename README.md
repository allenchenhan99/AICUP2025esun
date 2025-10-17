# Some notes 

## About Dataset
整包的訓練資料是一段連續的歷史轉帳資料。For example, txn_date & event_date是根據某天的相差日期來判定
acct_alert 為已知警示account，training data裡的是possible alerted accounts
警示帳戶資料內的event_date 之後隻交易紀錄不會出現在training data裡
時間以五分鐘為一個單位，並非聚合
資料集的帳戶註記為警示後，就不會有該帳戶的交易資訊
警示的日期為通報後發現先前的操作有異常，所以不代表當天有異常行為


## 警示帳戶原因
 - 帳戶出現異常交易（如短時間內頻繁小額轉帳或資金進出不符常規）
 - 帳戶許久未使用，突然有大量或異常交易
 - 短時間內過度使用銀行電子服務或設備，與過往習慣不符

## Workflow
1. Analyze these raw data
2. Feature Engineering
3. Modeling
4. Evaluating by metrics
5. 

## Feature Engineering
1. Trying to generate more usable features as possible sucha as: the toal number of transactions(intensity), in_cnt, out_cnt
    total volume, directional imbalance(bool), behavior diversity(#distinct channels used, #distinct currencies used)
