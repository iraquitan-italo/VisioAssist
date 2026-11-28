// Mesma URL usada em Frontend/index.html (webhook de PRODUCAO do n8n Cloud).
// Para trocar sem mexer no codigo: crie o arquivo .env com EXPO_PUBLIC_WEBHOOK_URL=...
export const WEBHOOK_URL: string =
  process.env.EXPO_PUBLIC_WEBHOOK_URL ??
  'https://italok1001.app.n8n.cloud/webhook/929d0dd3-6cde-426b-99ca-cace74054846';

// Nome do campo do arquivo no multipart: igual ao HTML (formData.append('data', ...)).
// O fluxo n8n mapeia este campo ("data") para o campo "imagem" da API.
export const CAMPO_IMAGEM = 'data';

// O HTML nao tem limite de espera; no celular evitamos ficar travado para sempre.
export const TEMPO_LIMITE_MS = 60000;

// A API rejeita imagens acima de 5 MB (RF07). Qualidade menor mantem a foto do celular abaixo disso.
export const QUALIDADE_FOTO = 0.5;
