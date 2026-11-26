# 一 啟動docker


cd /mnt/D/yhworkspace/edge_guide_diffussion


先確認 Dev Container CLI 是否存在：  

devcontainer --version  

如果有顯示版本號，就直接執行：  

devcontainer up --workspace-folder .  

等待 Container 啟動完成，再執行：  

docker ps  

確認 Container 已經在執行後，進入 Container：\
devcontainer exec --workspace-folder . bash