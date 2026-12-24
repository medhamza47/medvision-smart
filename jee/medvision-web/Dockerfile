# Le build est fait sur l'hôte (npm run build) ; l'image ne contient que les fichiers statiques.
FROM nginx:1.27-alpine
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY dist/ /usr/share/nginx/html/
