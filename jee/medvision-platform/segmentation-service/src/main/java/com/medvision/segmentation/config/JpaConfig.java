package com.medvision.segmentation.config;

import org.springframework.boot.autoconfigure.domain.EntityScan;
import org.springframework.context.annotation.Configuration;
import org.springframework.data.jpa.repository.config.EnableJpaRepositories;

/**
 * Entités et dépôts du service ET du module commun (outbox, idempotence). Placé hors de la classe principale
 * pour que les tests en tranche web (@WebMvcTest) ne démarrent pas JPA.
 */
@Configuration
@EntityScan("com.medvision")
@EnableJpaRepositories(basePackages = "com.medvision", considerNestedRepositories = true)
public class JpaConfig {
}
