package com.medvision.common.messaging;

import com.fasterxml.jackson.databind.ObjectMapper;
import org.springframework.amqp.support.converter.Jackson2JsonMessageConverter;
import org.springframework.amqp.support.converter.MessageConverter;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;

/** Les messages sont du JSON (enveloppe) ; le type cible est déduit du paramètre de la méthode d'écoute. */
@Configuration
public class MessagingConfig {
    @Bean
    MessageConverter jsonMessageConverter(ObjectMapper mapper) {
        Jackson2JsonMessageConverter c = new Jackson2JsonMessageConverter(mapper);
        c.setAlwaysConvertToInferredType(true);
        return c;
    }
}
